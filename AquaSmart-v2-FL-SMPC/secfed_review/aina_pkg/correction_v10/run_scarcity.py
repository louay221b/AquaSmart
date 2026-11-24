"""V10: pre-registered local-training-data scarcity sweep (retrospective).

The only manipulated factor is the number of local TRAINING examples per site.
Every method receives the same examples. Original V5/V6 validation-selected
hyperparameters are held fixed. No test metrics are used for model selection.

IMPORTANT: This compares the *predictive arm*, not repeated networked SecAgg.
The full-cap point should reproduce the old V5/V6 test scores (plaintext).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'correction_v6'))
import run_bdg2 as bdg
v5 = bdg.v5
f = bdg.f
a = f.a
r = bdg.r

PROTOCOL = 'secfed-v10-scarcity-fixed-config-1'
CAPS = {'aquaculture': [5, 10, 15, 20, 30, 3000],
        'bdg2': [25, 50, 100, 300, 1000, 3000]}
MANIFESTS = {'aquaculture': HERE/'references/v5_intervals_manifest.json',
             'bdg2': HERE/'references/v6_bdg2_manifest.json'}
ORIGINAL_TESTS = {'aquaculture': HERE/'references/v5_intervals_test.json',
                  'bdg2': HERE/'references/v6_bdg2_test.json'}
METHODS = ('local_ridge_common', 'fedavg', 'personalized_sgd', 'local_mean')


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def rng_for(seed: int, site: str) -> np.random.Generator:
    """Stable across machines and independent of iteration order."""
    msg = f'{PROTOCOL}|{seed}|{site}'.encode('utf-8')
    key = int.from_bytes(hashlib.sha256(msg).digest()[:8], 'big')
    return np.random.default_rng(key)


def nested_indices(n: int, cap: int, seed: int, site: str) -> np.ndarray:
    """Nested uniform subsets: lower-cap indices always occur at higher caps."""
    if n < 1 or cap < 1:
        raise ValueError('n and cap must be positive')
    if cap >= n:
        return np.arange(n)
    return np.sort(rng_for(seed, site).permutation(n)[:cap])


def _scores_to_simple(scores: dict) -> dict:
    out = {k: scores[k] for k in ('micro', 'macro', 'r2') if k in scores}
    out['per_site'] = scores['per_site'] if 'per_site' in scores else scores['per_pond']
    return out


def _predictive_models(S: dict, frozen_rec: dict, seed: int) -> dict:
    """Use exactly the original model family and frozen V5/V6 configs."""
    c = frozen_rec['global_config']
    w = f.global_fit(S, c, seed, mode='plain')['w']
    alpha, lam = frozen_rec['local_common']
    assert float(lam) == 0.0, 'Local ridge must not contain a global proximal penalty'
    local = {site: a.proximal(*pair[0], w, float(alpha), 0.0) for site, pair in S.items()}
    pc = frozen_rec['sgd_config']
    personal = f.adapt(w, S, pc['alpha'], seed, pc['epochs'], pc['lr'])
    mean = {site: np.r_[np.zeros(pair[0][0].shape[1]), pair[0][1].mean()]
            for site, pair in S.items()}
    return {'local_ridge_common': local, 'fedavg': dict.fromkeys(S, w),
            'personalized_sgd': personal, 'local_mean': mean}


def read_original(dataset: str, path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing original frozen manifest: {path}')
    m = json.loads(path.read_text(encoding='utf-8'))
    expected = v5.BASE if dataset == 'aquaculture' else bdg.PROTO
    if m['protocol'] != expected or m.get('quick') is True:
        raise ValueError('Not a full V5/V6 frozen selection manifest')
    seeds = [x['seed'] for x in m['runs']]
    if seeds != [0, 1, 2, 3, 4]:
        raise ValueError('V10 pre-registers five original seeds: 0..4')
    return m


def build_plan(dataset: str, manifest_path: Path) -> dict:
    src = read_original(dataset, manifest_path)
    config_fields = ('seed', 'global_config', 'local_common', 'sgd_config')
    frozen = [{k: record[k] for k in config_fields} for record in src['runs']]
    return {
        'protocol': PROTOCOL, 'dataset': dataset, 'caps_per_site': CAPS[dataset],
        'cap_units': 'weight intervals' if dataset == 'aquaculture' else 'building-hours',
        'method_keys': list(METHODS),
        'seeds': [0, 1, 2, 3, 4],
        'source_protocol': src['protocol'], 'source_manifest_sha256': sha(manifest_path),
        'source_code_sha256': src['code_sha256'],
        'frozen_models': frozen,
        'pre_registered_choices': {
            'cohort': 'the exact sites in the original V5/V6 audit',
            'time_split': 'unchanged original calendar',
            'outer_test': 'unchanged, no test sampling',
            'training_pool': 'fit + inner-validation, matching original V5/V6 refit',
            'sampling': 'nested uniform subsets inside the original refit pool, deterministic per seed/site',
            'preprocessing': 'recomputed from selected training rows only, including pooled scaler',
            'hyperparameters': 'frozen at previously validated full-cap selections for each seed',
            'baseline': 'local ridge with the original shared-alpha choice; also local mean',
            'prediction': 'plaintext FedAvg + local SGD; crypto equivalence is demonstrated in V7 separately',
            'primary_endpoint': 'test micro-RMSE; macro-RMSE and site win counts are secondary',
            'exploratory_warning': 'datasets and test windows were previously examined; NOT an independent confirmatory test',
        },
    }


def prepare_aqua(data_dir: Path, original: dict):
    ponds, cleaning = f.load_ponds(data_dir)
    parts, counts, audit = v5.partition(ponds)
    if cleaning != original['data'] or counts != original['counts'] or audit != original['audit']:
        raise ValueError('Aquaculture source data/cohort/calendar differ from V5: stop')
    # Every interval is indivisible. Fit and validation are pooled for the
    # previously fixed hyperparameter config, exactly as in V5 refit.
    paired = {site: (pd.concat([x[0], x[1]], ignore_index=True), x[2])
              for site, x in parts.items()}
    return paired


def run_aquaculture(data_dir: Path, plan: dict, original: dict) -> list[dict]:
    pairs = prepare_aqua(data_dir, original)
    aggregates = {}
    for site, (train, test) in sorted(pairs.items()):
        agg = train.groupby('interval', sort=False).agg({**{c: 'mean' for c in a.FE},
                                                         a.TARGET: 'first'}).reset_index()
        aggregates[site] = (agg, test)
    out = []
    for rec in plan['frozen_models']:
        seed = rec['seed']
        for cap in plan['caps_per_site']:
            selected = {}
            sizes = {}
            for site, (train, test) in sorted(aggregates.items()):
                ix = nested_indices(len(train), cap, seed, site)
                # Groupby by interval inside prepare_two remains a no-op.
                selected[site] = (train.iloc[ix].copy(), test)
                sizes[site] = len(ix)
            S = a.prepare_two(selected, seed, 3000, 'intervals')
            models = _predictive_models(S, rec, seed)
            result = {k: _scores_to_simple(a.metrics(model, S)) for k, model in models.items()}
            out.append({'seed': seed, 'cap': cap, 'actual_train_sizes': sizes,
                        'scores': result})
            print('Aqua',seed,cap,'local',round(result['local_ridge_common']['micro'],4),
                  'personal',round(result['personalized_sgd']['micro'],4), flush=True)
    return out


def _prepare_bdg_samples(samples: dict, names: list[str], seed: int, cap: int) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    raw = {}
    sizes = {}
    for site in names:
        full = samples[(seed, site, 'train')]
        ids = nested_indices(len(full), cap, seed, site)
        raw[site] = full[ids]
        sizes[site] = len(ids)
    X = np.vstack([raw[site][:, :bdg.D] for site in names])
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    S = {}
    for site in names:
        rows = raw[site]
        xy = ((rows[:, :bdg.D] - mu) / sd, rows[:, bdg.D])
        S[site] = (xy, xy)
    return S, sizes, mu, sd


def run_bdg2(data_dir: Path, plan: dict, original: dict) -> list[dict]:
    audit = original['audit']
    names = audit['eligible_for_training']
    if len(names) != 15:
        raise ValueError('Unexpected BDG2 cohort; expected original 15 sites')
    # A single pass through source test data, using the exact old linear
    # sufficient-statistic evaluation and original 3000-per-site samples.
    samples, moments, counts = bdg.collect(data_dir, audit, [0,1,2,3,4], 'test')
    if any(len(samples[(s, n, 'train')]) != 3000 for s in range(5) for n in names):
        raise ValueError('Missing original full-cap 3000 samples')
    out = []
    with bdg.dimension():
        for rec in plan['frozen_models']:
            seed = rec['seed']
            for cap in plan['caps_per_site']:
                S, sizes, mu, sd = _prepare_bdg_samples(samples, names, seed, cap)
                models = _predictive_models(S, rec, seed)
                result = {k: _scores_to_simple(bdg.moment_scores(model, moments, mu, sd))
                          for k, model in models.items()}
                out.append({'seed': seed, 'cap': cap, 'actual_train_sizes': sizes,
                            'scores': result})
                print('BDG2',seed,cap,'local',round(result['local_ridge_common']['micro'],4),
                      'personal',round(result['personalized_sgd']['micro'],4), flush=True)
    return out


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for cap in sorted(set(row['cap'] for row in rows)):
        sub = [row for row in rows if row['cap'] == cap]
        if len(sub) != 5:
            raise ValueError('Exactly 5 seeds required per cap')
        methods = {}
        for method in METHODS:
            metrics = {}
            for metric in ('micro', 'macro'):
                v = np.array([x['scores'][method][metric] for x in sub], dtype=float)
                metrics[metric] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)),
                                   'by_seed': [float(t) for t in v]}
            methods[method] = metrics
        differences = np.array([x['scores']['local_ridge_common']['micro']
                                - x['scores']['personalized_sgd']['micro'] for x in sub])
        wins = []
        for row in sub:
            l = row['scores']['local_ridge_common']['per_site']
            p = row['scores']['personalized_sgd']['per_site']
            wins.append(sum(p[name] < l[name] for name in l))
        out.append({'cap': cap, 'methods': methods,
                    'local_minus_personal_micro': {'mean': float(differences.mean()),
                                                   'by_seed': [float(v) for v in differences]},
                    'personal_site_wins_vs_local_by_seed': wins,
                    'actual_train_sizes_seed0': sub[0]['actual_train_sizes']})
    return out


def verify_full_cap(rows: list[dict], original_test_path: Path | None, tolerance: float = 1e-6) -> dict:
    """Only a numerical reproduction audit, NOT a selection based on test."""
    if original_test_path is None:
        return {'status': 'not_checked', 'reason': 'original test JSON was not provided'}
    original = json.loads(original_test_path.read_text(encoding='utf-8'))
    full = {x['seed']: x for x in rows if x['cap'] == 3000}
    if len(full) != 5:
        raise AssertionError('Missing full-cap reproduction')
    worst = 0.0
    for old in original['runs']:
        now = full[old['seed']]['scores']
        for name in ('local_ridge_common','fedavg','personalized_sgd'):
            for metric in ('micro', 'macro'):
                worst = max(worst, abs(now[name][metric] - old['test'][name][metric]))
    if worst > tolerance:
        raise AssertionError(f'Full-cap result differs from original V5/V6: max RMSE diff = {worst:.9g}')
    return {'status': 'passed', 'max_abs_rmse_difference': worst, 'tolerance': tolerance,
            'original_test_sha256': sha(original_test_path)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['aquaculture','bdg2'], required=True)
    ap.add_argument('--phase', choices=['freeze', 'test'], required=True)
    ap.add_argument('--dataset-dir', type=Path)
    ap.add_argument('--output-dir', type=Path, default=Path('scarcity_results'))
    ap.add_argument('--source-manifest', type=Path)
    ap.add_argument('--original-test', type=Path, help='For full-cap V5/V6 reproduction audit')
    ap.add_argument('--plan-sha256', help='Required exact hash of frozen plan for test')
    ap.add_argument('--accept-retrospective-test', action='store_true')
    args = ap.parse_args()
    srcpath = args.source_manifest or MANIFESTS[args.dataset]
    original = read_original(args.dataset, srcpath)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    p = args.output_dir / f'{args.dataset}_scarcity_plan.json'
    result_path = args.output_dir / f'{args.dataset}_scarcity_test.json'
    if args.phase == 'freeze':
        if p.exists():
            ap.error('Frozen plan already exists; choose a new directory instead of overwriting')
        plan = build_plan(args.dataset, srcpath)
        f.dump(p, plan)
        print('FROZEN PLAN:',p, '\nSHA256:',sha(p), flush=True)
        return
    if not args.accept_retrospective_test or not args.dataset_dir or not args.plan_sha256:
        ap.error('Test requires --dataset-dir, --plan-sha256 and --accept-retrospective-test')
    if not p.is_file() or result_path.exists():
        ap.error('Require existing frozen plan and an unused result destination')
    if sha(p) != args.plan_sha256:
        raise ValueError('Frozen plan SHA256 mismatch')
    plan = json.loads(p.read_text(encoding='utf-8'))
    if plan != build_plan(args.dataset, srcpath):
        raise ValueError('Frozen plan and source manifest differ')
    if args.dataset == 'aquaculture':
        records = run_aquaculture(args.dataset_dir, plan, original)
    else:
        records = run_bdg2(args.dataset_dir, plan, original)
    audit = verify_full_cap(records, args.original_test or ORIGINAL_TESTS[args.dataset])
    result = {'protocol': PROTOCOL, 'dataset': args.dataset, 'plan_sha256':sha(p),
              'records':records, 'summary':summarize(records),
              'full_cap_reproduction':audit,
              'notes': ['Retrospective follow-up of previously inspected test; exploratory only',
                        'Fixed full-data selected hyperparameters; sensitivity to data scarcity, not cap-specific optimal tuning',
                        'Local and personalized models use exactly identical local subsamples',
                        'Pooled preprocessing is re-fit to selected training samples; not privacy-preserving',
                        'Plaintext FedAvg training for predictive comparison; cryptographic aggregation not repeated',
                        'Five seeds are not independent temporal replications',
                        'At small caps, subsets can be nested within the original capped BDG2 samples']}
    f.dump(result_path,result)
    print('SAVED:',result_path,'\nFULL-CAP REPRODUCTION:',audit, flush=True)

if __name__ == '__main__':
    main()
