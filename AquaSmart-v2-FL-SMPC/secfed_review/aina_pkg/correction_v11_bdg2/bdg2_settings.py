"""Frozen BDG2 cohort and run metadata; separate domain-bound protocol."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
VERSION = "secfed-v11-bdg2-independent-v1"
DIM = 7
MODEL_DIM = DIM + 1
STATS_DIM = DIM * 2
METRICS_DIM = 6
STATS_SCALE = 10**12


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def plan_for_seed(path, seed):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    if plan.get('protocol') != VERSION or plan.get('dimension') != DIM:
        raise ValueError('Not a V11-BDG2 frozen plan')
    plan['sites'] = dict(sorted(plan['sites'].items()))
    if len(plan['sites']) != 15 or any(info['train'] <= 0 or info['test'] <= 0 for info in plan['sites'].values()):
        raise ValueError('Expected fifteen eligible BDG2 sites with nonempty train/test sets')
    matches = [r for r in plan['runs'] if r['seed'] == seed]
    if len(matches) != 1 or set(matches[0]['bundle_sha256']) != set(plan['sites']):
        raise ValueError('Missing seed or bundle hashes')
    return plan, matches[0], hashlib.sha256(raw).hexdigest()


def session_id(run_id, plan_hash, seed, phase):
    return f'{VERSION}:{run_id}:{plan_hash}:{seed}:{phase}'
