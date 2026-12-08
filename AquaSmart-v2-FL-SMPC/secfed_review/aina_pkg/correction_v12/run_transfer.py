"""V12A: retrospective leave-one-site-out knowledge transfer (BDG2).
Uses V6 audited data and frozen configurations; no new cryptographic execution.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = 'secfed-v12a-bdg2-loso-transfer-1'
CAPS = (0, 5, 10, 25, 50, 100)
METHODS = ('donor_mean', 'fed_global', 'local_mean', 'local_ridge', 'local_ridge_shared_scaler', 'fed_personalized')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def indices(n, cap, seed, site):
    if not 0 <= cap <= n:
        raise ValueError('cap outside pool')
    key = int.from_bytes(hashlib.sha256(f'{PROTOCOL}|{seed}|{site}'.encode()).digest()[:8], 'big')
    return np.sort(np.random.default_rng(key).permutation(n)[:cap])


def scaler(rows):
    x = np.vstack([r[:, :-1] for r in rows])
    mu, sd = x.mean(0), x.std(0)
    return mu, np.where(sd < 1e-8, 1., sd)


def pair(rows, mu, sd):
    xy = ((rows[:, :-1]-mu)/sd, rows[:, -1])
    return xy, xy


def donor_data(raw, target):
    donors = {n: r for n, r in raw.items() if n != target}
    if len(donors) < 2:
        raise ValueError('need at least two donor sites')
    mu, sd = scaler(list(donors.values()))
    return donors, {n: pair(r, mu, sd) for n,r in donors.items()}, mu, sd


def dependencies():
    sys.path.insert(0, str(ROOT/'correction_v10'))
    import run_scarcity as v10
    return v10, v10.bdg, v10.f, v10.a


def make_plan(v10, source):
    original = v10.read_original('bdg2', source)
    sites = sorted(original['audit']['eligible_for_training'])
    if len(sites) != 15 or len(set(sites)) != 15:
        raise ValueError('Expected 15 distinct audited BDG2 sites')
    return {'protocol': PROTOCOL, 'source_sha256': sha(source), 'script_sha256': sha(__file__),
            'sites': sites, 'seeds': list(range(5)), 'caps': list(CAPS),
            'donor_cap': 3000, 'methods': list(METHODS),
            'frozen_models': [{k:r[k] for k in ('seed','global_config','local_common','sgd_config')} for r in original['runs']],
            'primary_endpoint': 'equal-weight mean target-site RMSE across site/seed pairs; paired gain vs local ridge at each positive cap',
            'notes': ['Retrospective; same audited V6 test calendar, previously examined.',
                      'Target excluded from collective training and donor scaler; frozen hyperparameters were historically selected using the full cohort, including target sites.',
                      'Nested uniform target training subsets, not prospective arrival chronology.',
                      'Only the target is scored; donor samples remain fixed within seed.',
                      'Local-only ridge has local scaler; shared-scaler ridge is a diagnostic control.',
                      'At zero target observations no local-only or adapted model is fitted.',
                      'Plaintext FedAvg; no cryptographic claim for this campaign.',
                      'Five seeds share the same test calendar; no independence/significance claim.']}


def fit_target(raw, target, rec, bdg, f, a, moments):
    seed = rec['seed']
    donors, S, mu, sd = donor_data(raw, target)
    w = f.global_fit(S, rec['global_config'], seed, mode='plain')['w']
    donor_mean = np.concatenate([v[:, -1] for v in donors.values()]).mean()
    alpha, lam = rec['local_common']
    if float(lam) != 0.:
        raise ValueError('Expected pure local ridge alpha')
    pc = rec['sgd_config']
    D = bdg.D
    def score(theta, m, s):
        ans = bdg.moment_scores({target: theta}, {target: moments[target]}, m, s)
        return float(ans['micro'])
    global_rmse = score(w, mu, sd)
    mean_rmse = score(np.r_[np.zeros(D), donor_mean], mu, sd)
    records = []
    for cap in CAPS:
        r = raw[target][indices(len(raw[target]), cap, seed, target)]
        scores = dict.fromkeys(METHODS)
        scores.update(fed_global=global_rmse, donor_mean=mean_rmse)
        if cap:
            lm, ls = scaler([r])
            local_pair = pair(r, lm, ls)
            shared_pair = pair(r, mu, sd)
            zeros = np.zeros(D+1)
            local = a.proximal(*local_pair[0], zeros, float(alpha), 0.)
            control = a.proximal(*shared_pair[0], zeros, float(alpha), 0.)
            personal = f.adapt(w.copy(), {target: shared_pair}, pc['alpha'], seed, pc['epochs'], pc['lr'])[target]
            scores.update(local_mean=score(np.r_[np.zeros(D), r[:, -1].mean()], lm, ls),
                          local_ridge=score(local, lm, ls),
                          local_ridge_shared_scaler=score(control, mu, sd),
                          fed_personalized=score(personal, mu, sd))
        if any(v is not None and not np.isfinite(v) for v in scores.values()):
            raise ValueError('nonfinite RMSE')
        records.append({'target': target, 'seed': seed, 'cap': cap, 'donors': sorted(donors),
                        'donor_train_rows': sum(map(len, donors.values())), 'target_train_rows': len(r),
                        'test_rows': int(moments[target][D,D]), 'rmse': scores})
    return records


def summarize(records):
    out = []
    for cap in CAPS:
        rs = [r for r in records if r['cap'] == cap]
        if not rs:
            continue
        row = {'cap': cap, 'site_seed_pairs': len(rs)}
        for m in METHODS:
            vals = [r['rmse'][m] for r in rs if r['rmse'][m] is not None]
            row[m+'_mean_rmse'] = float(np.mean(vals)) if vals else None
        pairs = [(r['rmse']['local_ridge'], r['rmse']['fed_personalized']) for r in rs if r['rmse']['local_ridge'] is not None]
        if pairs:
            l, p = np.array(pairs).T
            row.update(mean_paired_gain=float(np.mean(l-p)), wins=int(np.sum(p<l)), ties=int(np.sum(p==l)), losses=int(np.sum(p>l)))
        else:
            row.update(mean_paired_gain=None, wins=None, ties=None, losses=None)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=['freeze','test'])
    ap.add_argument('--dataset-dir', type=Path)
    ap.add_argument('--output-dir', type=Path, default=Path('transfer_v12a_results'))
    ap.add_argument('--plan-sha256')
    ap.add_argument('--accept-retrospective-test', action='store_true')
    args = ap.parse_args()
    v10, bdg, f, a = dependencies()
    source = v10.MANIFESTS['bdg2']
    plan = make_plan(v10, source)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out/'v12a_plan.json'
    result_path = out/'v12a_results.json'
    csv_path = out/'v12a_summary.csv'
    if args.phase == 'freeze':
        f.dump(plan_path, plan)
        print('FROZEN PLAN:', plan_path, '\nSHA256:', sha(plan_path))
        return
    if not args.dataset_dir or not args.plan_sha256 or not args.accept_retrospective_test:
        ap.error('test requires dataset-dir, plan-sha256, accept-retrospective-test')
    if sha(plan_path) != args.plan_sha256 or json.loads(plan_path.read_text(encoding='utf-8')) != plan:
        raise ValueError('Frozen plan mismatch')
    if result_path.exists() or csv_path.exists():
        raise FileExistsError('Choose a fresh output directory; no overwrite')
    original = v10.read_original('bdg2', source)
    samples, moments, _ = bdg.collect(args.dataset_dir, original['audit'], plan['seeds'], 'test')
    records = []
    with bdg.dimension():
        for rec in plan['frozen_models']:
            seed = rec['seed']
            raw = {n: samples[(seed,n,'train')] for n in plan['sites']}
            if any(len(r) != 3000 for r in raw.values()):
                raise ValueError('Expected frozen 3000 samples per site')
            for target in plan['sites']:
                records.extend(fit_target(raw, target, rec, bdg, f, a, moments))
                print(f'Seed {seed} target {target}: completed {len(records)}/450 scenarios', flush=True)
    if len(records) != 450:
        raise AssertionError('Incomplete experiment')
    summary = summarize(records)
    f.dump(result_path, {'plan_sha256': sha(plan_path), 'protocol': PROTOCOL, 'records': records, 'summary': summary, 'notes':plan['notes']})
    with csv_path.open('x', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    print('SAVED:', result_path, csv_path, flush=True)


if __name__ == '__main__':
    main()
