"""Independent SecFed coordinator and client services over persistent mTLS."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import time

from cryptography.hazmat.primitives import serialization
import numpy as np

from settings import (
    METRICS_DIM, MODEL_DIM, SCALE, STATS_DIM, STATS_SCALE, VERSION, SecureAggregationError,
    SecureClient, SecureServer, _client_tls_context, _recv_frame, _send_frame,
    _server_tls_context, _subject_cn, plan_for_seed, read_json, session_id, write_json,
)


class Peer:
    def __init__(self, sock):
        self.sock = sock
        self.sent_bytes = 0
        self.received_bytes = 0

    def send(self, message):
        self.sent_bytes += _send_frame(self.sock, message)

    def receive(self, kind, field):
        message, size = _recv_frame(self.sock)
        self.received_bytes += size
        if set(message) != {"kind", field} or message["kind"] != kind:
            raise SecureAggregationError(f"Expected a {kind} frame")
        return message[field]


def enroll_connections(listener, context, names, stack, timeout):
    peers = {}
    for _ in names:
        try:
            raw, _ = listener.accept()
        except TimeoutError as exc:
            raise TimeoutError(f"TLS roster incomplete ({len(peers)}/{len(names)})") from exc
        stack.enter_context(raw)
        raw.settimeout(timeout)
        sock = stack.enter_context(context.wrap_socket(raw, server_side=True))
        name = _subject_cn(sock.getpeercert())
        if name not in names or name in peers:
            raise SecureAggregationError("Unexpected or duplicate TLS identity")
        peers[name] = Peer(sock)
    return {name: peers[name] for name in names}


def collect(peers, kind, fields):
    packets = []
    for name, peer in peers.items():
        packet = peer.receive(kind, "packet")
        if (not isinstance(packet, dict) or set(packet) != fields
                or packet["client"] != name):
            raise SecureAggregationError(f"{kind} does not match the mTLS identity")
        packets.append(packet)
    return packets


def sum_at_coordinator(peers, server, session):
    started = time.perf_counter()
    before = sum(p.sent_bytes + p.received_bytes for p in peers.values())
    roster = collect(peers, "announce", {"version", "round", "client", "dh_pub", "signature"})
    for peer in peers.values():
        peer.send({"kind": "roster", "announcements": roster})
    uploads = collect(peers, "upload", {"version", "round", "client", "transcript", "masked", "signature"})
    aggregate, receipt = server.aggregate(roster, uploads, session)
    for peer in peers.values():
        peer.send({"kind": "aggregate", "sum": aggregate.tolist()})
    frame_bytes = sum(p.sent_bytes + p.received_bytes for p in peers.values()) - before
    return aggregate, {
        "frame_bytes": frame_bytes,
        "wall_sec": time.perf_counter() - started,
        "transcript_sha256": receipt["transcript_hash"],
        "n_masked_uploads": receipt["n_clients"],
    }


def sum_at_client(peer, client, keys, contribution, session, dimension, scale=SCALE):
    peer.send({"kind": "announce", "packet": client.start_round(session)})
    roster = peer.receive("roster", "announcements")
    packet = client.mask_update(contribution, roster, keys, tuple(keys), dimension, scale)
    peer.send({"kind": "upload", "packet": packet})
    aggregate = np.asarray(peer.receive("aggregate", "sum"), dtype=float)
    if aggregate.shape != (dimension,) or not np.isfinite(aggregate).all():
        raise SecureAggregationError("Invalid aggregate vector")
    return aggregate


def isolation_probe():
    paths = [
        "/input/site.csv", "/secrets/identity.pem", "/output/personalized.json",
        "/proc/self/root/input/site.csv", "/inbox", "/workspace",
    ]
    blocked = []
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except (FileNotFoundError, PermissionError):
            blocked.append(path)
        else:
            os.close(fd)
            raise RuntimeError(f"Coordinator unexpectedly has access to {path}")
    return {"unreadable_paths": blocked,
            "mount_namespace": os.readlink("/proc/self/ns/mnt"),
            "pid_namespace": os.readlink("/proc/self/ns/pid")}


def coordinator(args, plan, run, plan_hash, keys):
    twin_task = plan.get("task") == "pond_twin"
    metric_dim = 10 if twin_task else METRICS_DIM
    probe = isolation_probe() if args.isolation_probe else None
    context = _server_tls_context(args.ca, args.cert, args.tls_key)

    def session(phase):
        return session_id(args.run_id, plan_hash, run["seed"], phase)

    with ExitStack() as stack:
        listener = stack.enter_context(socket.create_server((args.host, args.port)))
        listener.settimeout(args.timeout)
        address = listener.getsockname()
        print(f"READY {address[1]}", flush=True)
        started = time.perf_counter()
        peers = enroll_connections(listener, context, tuple(keys), stack, args.timeout)
        before_training = time.perf_counter()
        scaler, scaling = sum_at_coordinator(
            peers, SecureServer(keys, STATS_DIM, scale=STATS_SCALE), session("scaler")
        )
        history = []
        model_server = SecureServer(keys, MODEL_DIM)
        for index in range(1, run["global_config"]["rounds"] + 1):
            model, record = sum_at_coordinator(peers, model_server, session(f"train/{index}"))
            history.append({"round": index, "model": model.tolist(), **record})
        metrics, evaluation = sum_at_coordinator(
            peers, SecureServer(keys, metric_dim), session("test-metrics")
        )
        write_json(args.output, {
            "protocol": VERSION, "plan_sha256": plan_hash, "run_id": args.run_id,
            **({"task": "pond_twin"} if twin_task else {}),
            "seed": run["seed"], "sites": list(keys), "tls_versions": sorted({
                peer.sock.version() for peer in peers.values()
            }),
            "connection_wall_sec": before_training - started, "scaler": scaler.tolist(),
            "scaling": scaling, "rounds": history,
            "aggregate_test_moments": metrics.tolist(), "evaluation": evaluation,
            "coordinator_isolation": probe,
        })


def client(args, plan, run, plan_hash, keys):
    from learning import (
        FEATURE_SCALE, feature_moments, load_site, local_step, normalize, normalizer, personalize,
        test_contribution,
    )

    if args.site not in keys:
        raise ValueError("Unknown site identity")
    sign_key = serialization.load_pem_private_key(args.identity_key.read_bytes(), password=None)
    secure_client = SecureClient(args.site, signing_key=sign_key)
    if secure_client.identity_public_key != keys[args.site]:
        raise ValueError("Local signing key differs from the pinned public key")
    twin_task = plan.get("task") == "pond_twin"
    feature_scale, metric_dim = FEATURE_SCALE, METRICS_DIM
    if twin_task:
        import pond_twin
        load_site, feature_scale = pond_twin.load_site, pond_twin.FEATURE_SCALE
        metric_dim = 2 * len(pond_twin.METHODS)
    data = load_site(args.dataset, plan, args.site)
    counts = {name: info["train"] for name, info in plan["sites"].items()}
    test_count = sum(info["test"] for info in plan["sites"].values())
    context = _client_tls_context(args.ca, args.cert, args.tls_key)

    def session(phase):
        return session_id(args.run_id, plan_hash, run["seed"], phase)

    with socket.create_connection((args.host, args.port), timeout=args.timeout) as raw:
        with context.wrap_socket(raw, server_hostname=args.server_dns) as sock:
            peer = Peer(sock)
            stats = feature_moments(data[0][0], sum(counts.values()))
            aggregate = sum_at_client(peer, secure_client, keys, stats, session("scaler"), STATS_DIM, STATS_SCALE)
            scaler = normalizer(aggregate, feature_scale)
            data = normalize(data, scaler)
            model = np.zeros(MODEL_DIM)
            rng = np.random.default_rng(run["seed"])
            conf = run["global_config"]
            for index in range(1, conf["rounds"] + 1):
                contribution = local_step(data, args.site, counts, model, conf, rng)
                model = sum_at_client(
                    peer, secure_client, keys, contribution, session(f"train/{index}"), MODEL_DIM
                )
            personal = personalize(data, args.site, tuple(keys), model, run)
            if twin_task:
                test = pond_twin.test_contribution(data, model, personal, len(keys), test_count, conf["alpha"])
            else:
                test = test_contribution(data, model, personal, len(keys), test_count)
            sum_at_client(peer, secure_client, keys, test, session("test-metrics"), metric_dim)
            if args.personal_output:
                output = {"site": args.site, "parameters": personal.tolist()}
                if twin_task:
                    output["scaler"] = [part.tolist() for part in scaler]
                write_json(args.personal_output, output)
            if args.isolation_probe:
                print(f"SITE_NS {os.readlink('/proc/self/ns/mnt')} {os.readlink('/proc/self/ns/pid')}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("coordinator", "site"))
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--server-dns", default="localhost")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--ca", type=Path, required=True)
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--tls-key", type=Path, required=True)
    p.add_argument("--identities", type=Path, required=True)
    p.add_argument("--isolation-probe", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--site")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--identity-key", type=Path)
    p.add_argument("--personal-output", type=Path)
    args = p.parse_args()
    if args.role == "coordinator" and not args.output:
        p.error("Coordinator requires --output")
    if args.role == "site" and not all((args.site, args.dataset, args.identity_key)):
        p.error("Site requires --site, --dataset and --identity-key")
    plan, run, plan_hash = plan_for_seed(args.plan, args.seed)
    pinned = read_json(args.identities)
    if set(pinned) != set(plan["sites"]):
        raise SecureAggregationError("Pinned identity roster differs from the public plan")
    keys = {name: bytes.fromhex(pinned[name]) for name in plan["sites"]}
    if args.role == "coordinator":
        coordinator(args, plan, run, plan_hash, keys)
    else:
        client(args, plan, run, plan_hash, keys)


if __name__ == "__main__":
    main()
