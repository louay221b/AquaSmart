"""Launch one coordinator and eight site sandboxes on Linux with Bubblewrap."""
import argparse
from pathlib import Path
import os
import secrets
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

from settings import BASE, HERE, plan_for_seed, read_json, write_json

FILES = {
    "correction_v1": ("protocol.py", "run_corrected.py"),
    "correction_v2": ("run_personalized.py",),
    "correction_v3": ("run_adaptive.py",),
    "correction_v4": ("run_frozen.py",),
    "correction_v5": ("run_synchronized.py",),
    "correction_v7/vendor/fl_smpc": (
        "__init__.py", "secure_aggregation.py", "secure_aggregation_v44.py", "tls_secagg_v45.py",
    ),
    "correction_v11": ("settings.py", "enrollment.py", "roles.py", "learning.py", "pond_twin.py"),
    "sims": ("rcore.py",),
}


def stage_code(directory):
    for project_dir, files in FILES.items():
        dst = directory / project_dir
        dst.mkdir(parents=True)
        for file in files:
            shutil.copyfile(BASE / project_dir / file, dst / file)


def bwrap(code, args, *mounts):
    command = [
        "bwrap", "--unshare-all", "--unshare-user", "--share-net", "--disable-userns", "--die-with-parent",
        "--cap-drop", "ALL", "--clearenv", "--setenv", "PATH", "/usr/bin",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--chdir", "/app", "--ro-bind", str(code), "/app",
    ]
    prefixes = {Path(sys.prefix), Path(sys.base_prefix)}
    for prefix in sorted(prefixes):
        if prefix != Path("/usr"):
            command.extend(("--ro-bind", str(prefix), str(prefix)))
    for option, src, dst in mounts:
        command.extend((option, str(src), dst))
    return command + ["--", sys.executable, f"/app/correction_v11/{args[0]}", *args[1:]]


def run_experiment(args, directories, names, code, public):
    output = directories["coordinator"][0]
    run_id = secrets.token_hex(16)
    common = [
        "--plan", "/public/aqua_plan.json", "--seed", str(args.seed), "--run-id", run_id,
        "--ca", "/public/ca.pem", "--identities", "/public/identities.json",
        "--cert", "/credentials/tls.crt", "--tls-key", "/secrets/tls.pem",
        "--timeout", str(args.timeout), "--isolation-probe",
    ]

    def service_command(name, command, *extra):
        _, private, inbox, site_output = directories[name]
        return bwrap(
            code, command, ("--ro-bind", public, "/public"),
            ("--ro-bind", private, "/secrets"),
            ("--ro-bind", inbox / "tls.crt", "/credentials/tls.crt"),
            ("--bind", site_output, "/output"), *extra,
        )

    jobs = {}
    logs = {}
    with tempfile.TemporaryDirectory(prefix="secfed-v11-logs-") as log_dir:
        try:
            err_path = Path(log_dir) / "coordinator.stderr"
            with err_path.open("wb") as err:
                jobs["coordinator"] = subprocess.Popen(
                    service_command("coordinator", [
                        "roles.py", "coordinator", *common, "--port", "0",
                        "--output", "/output/server.json",
                    ]), stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                    text=True,
                )
            server = jobs["coordinator"]
            with selectors.DefaultSelector() as selector:
                selector.register(server.stdout, selectors.EVENT_READ)
                line = server.stdout.readline() if selector.select(args.timeout) else ""
            if not line.startswith("READY "):
                error = err_path.read_text(encoding="utf-8")
                raise RuntimeError(f"Coordinator failed to start. {error}")
            port = line.split()[1]
            for name in names:
                if name == args.omit_site:
                    continue
                logs[name] = Path(log_dir) / name
                with logs[name].open("wb") as log:
                    jobs[name] = subprocess.Popen(
                        service_command(name, [
                            "roles.py", "site", *common, "--port", port, "--site", name,
                            "--dataset", "/input/site.csv",
                            "--identity-key", "/secrets/identity.pem",
                            "--personal-output", "/output/personalized.json",
                        ], ("--ro-bind", args.dataset_dir / f"{name}.csv", "/input/site.csv")),
                        stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                    )
            server.wait(timeout=max(args.timeout * 6, 120))
            expected = output / "output" / "server.json"
            if args.omit_site:
                err = err_path.read_text(encoding="utf-8")
                roster_error = f"TLS roster incomplete ({len(names) - 1}/{len(names)})"
                if server.returncode == 0 or expected.exists() or roster_error not in err:
                    raise RuntimeError(f"Expected a timeout without an aggregate. {err}")
                return {"omitted_site": args.omit_site, "authenticated_sites": len(names) - 1,
                        "expected_sites": len(names), "aborted": True, "aggregate_emitted": False}
            if server.returncode:
                errors = [f"{name}: {path.read_text(encoding='utf-8')}" for name, path in logs.items()
                          if jobs[name].poll() not in (0, None)]
                raise RuntimeError(err_path.read_text(encoding="utf-8") + "\n".join(errors))
            evidence = read_json(expected)
            namespaces = {"coordinator": [evidence["coordinator_isolation"][k]
                            for k in ("mount_namespace", "pid_namespace")]}
            for name in names:
                if jobs[name].wait(timeout=args.timeout):
                    raise RuntimeError(f"Site {name} failed. {logs[name].read_text(encoding='utf-8')}")
                line = logs[name].read_text(encoding="utf-8").strip().splitlines()[-1].split()
                if line[0] != "SITE_NS" or len(line) != 3:
                    raise RuntimeError(f"Missing isolation evidence from {name}")
                namespaces[name] = line[1:]
            for index in (0, 1):
                observed = {value[index] for value in namespaces.values()}
                if len(observed) != len(namespaces):
                    raise RuntimeError("Coordinator and clients must have distinct namespaces")
            evidence["namespace_evidence"] = namespaces
            return evidence
        finally:
            for proc in jobs.values():
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=10)
                if proc.stdout is not None:
                    proc.stdout.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset-dir", type=Path, required=True)
    cli.add_argument("--plan", type=Path, default=HERE / "aqua_plan.json")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--timeout", type=float, default=60)
    cli.add_argument("--omit-site", help="Validate fail-closed behavior with one site absent")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Output already exists")
    if not shutil.which("bwrap"):
        cli.error("Install Bubblewrap or launch roles.py on separate Linux hosts")
    args.dataset_dir = args.dataset_dir.resolve()
    plan, _, _ = plan_for_seed(args.plan, args.seed)
    names = tuple(plan["sites"])
    if args.omit_site and args.omit_site not in names:
        cli.error("Omitted site must be in the plan")
    for name in names:
        if name != args.omit_site and not (args.dataset_dir / f"{name}.csv").is_file():
            cli.error(f"Missing original dataset for {name}")

    with tempfile.TemporaryDirectory(prefix="secfed-v11-") as temporary:
        root = Path(temporary)
        code, public, inbox = (root / subdir for subdir in ("code", "public", "inbox"))
        for folder in (public, inbox):
            folder.mkdir()
        shutil.copyfile(args.plan, public / "aqua_plan.json")
        stage_code(code)
        directories = {}
        provisioning = time.perf_counter()
        for name in ("coordinator", *names):
            actor = root / name
            private, request, output = actor / "secrets", inbox / name, actor / "output"
            for folder in (private, request, output):
                folder.mkdir(parents=True, mode=0o700)
            directories[name] = (actor, private, request, output)
            subprocess.run(
                bwrap(code, ["enrollment.py", "enroll", name, "/secrets", "/request"],
                      ("--bind", private, "/secrets"), ("--bind", request, "/request")),
                check=True,
            )
        subprocess.run(
            bwrap(code, ["enrollment.py", "issue", "/public/aqua_plan.json", "/inbox", "/public"],
                  ("--bind", public, "/public"), ("--bind", inbox, "/inbox")),
            check=True,
        )
        provisioning = time.perf_counter() - provisioning
        result = run_experiment(args, directories, names, code, public)
        result["lab_provisioning_wall_sec"] = provisioning
        write_json(args.output, result)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
