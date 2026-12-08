"""Public run parameters and the existing signed masking transport."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "correction_v7" / "vendor"))
from fl_smpc.secure_aggregation import SCALE, SecureAggregationError, SecureClient, SecureServer
from fl_smpc.tls_secagg_v45 import (
    _client_tls_context, _recv_frame, _send_frame, _server_tls_context, _subject_cn,
)

VERSION = "secfed-v11-aqua-fixed-roster"
FEATURE_SCALE = (40, 100, 14, 500, 5, 100)
D = len(FEATURE_SCALE)
STATS_DIM = 2 * D
STATS_SCALE = 10**12
MODEL_DIM = D + 1
METRICS_DIM = 6


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def plan_for_seed(path, seed):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    if plan["protocol"] != VERSION or len(plan["sites"]) < 3:
        raise ValueError("Expected the V11 plan and at least three sites")
    if plan.get("task", "weight") not in {"weight", "pond_twin"}:
        raise ValueError("Unknown site learning task")
    plan["sites"] = dict(sorted(plan["sites"].items()))
    if any(min(counts["train"], counts["test"]) < 1 for counts in plan["sites"].values()):
        raise ValueError("All sites must have train and test intervals")
    run = next(run for run in plan["runs"] if run["seed"] == seed)
    return plan, run, hashlib.sha256(raw).hexdigest()


def session_id(run_id, plan_hash, seed, phase):
    return f"{VERSION}:{run_id}:{plan_hash}:{seed}:{phase}"
