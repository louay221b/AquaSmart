"""Trusted LAB-ONLY preparation of per-site private bundles from the V6 dataset.

This preparer has access to the raw combined BDG2 CSVs. It is NOT a proof of
end-to-end data confidentiality against the dataset preparer.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from bdg2_settings import BASE, DIM, HERE, VERSION, read_json, sha
sys.path.insert(0, str(BASE / 'correction_v6'))
import run_bdg2 as b


def make_plan(manifest, audit, paths, samples, moments, output):
    if manifest['protocol'] != b.PROTO or manifest['audit'] != audit or manifest['quick']:
        raise ValueError('Frozen V6 full manifest and audit required')
    names = sorted(audit['eligible_for_training'])
    if len(names) != 15 or manifest['seeds'] != [0,1,2,3,4]:
        raise ValueError('Expected unchanged 15-site, five-seed BDG2 experiment')
    plan = {
        'protocol': VERSION, 'dimension': DIM,
        'source_v6_manifest_sha256': sha(paths['manifest']),
        'source_v6_audit_sha256': sha(paths['audit']),
        'source_raw_sha256': {k: v['sha256'] for k,v in audit['data'].items()},
        'case': 'building-energy contemporaneous log1p(kWh) estimation',
        'sites': {name: {'train': int(len(samples[0,name,'train'])),
                         'test': int(audit['sites'][name]['partitions']['test']['valid_rows'])}
                  for name in names},
        'runs': [],
    }
    for rec in manifest['runs']:
        seed = rec['seed']
        folder = output / 'private' / f'seed{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        digests = {}
        for name in names:
            train = samples[seed,name,'train'].astype(np.float64)
            M = moments[name]
            if train.shape[1] != DIM + 1 or M.shape != (DIM + 2,DIM + 2):
                raise ValueError('Unexpected V6 feature / moments shape')
            if round(float(M[DIM,DIM])) != plan['sites'][name]['test']:
                raise ValueError(f'Test count mismatch at {name}')
            target = folder / f'{name}.npz'
            if target.exists():
                raise FileExistsError(str(target))
            np.savez_compressed(target, train=train, test_moments=M)
            target.chmod(0o600)
            digests[name] = sha(target)
        plan['runs'].append({
            'seed': seed, 'global_config': rec['global_config'],
            'sgd_config': rec['sgd_config'], 'bundle_sha256': digests,
        })
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True,
                   help='V6 raw metadata.csv, weather.csv and electricity.csv')
    p.add_argument('--manifest',type=Path,default=HERE/'references/v6_bdg2_manifest.json')
    p.add_argument('--audit',type=Path,default=HERE/'references/v6_calendar_audit.json')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    output=args.out.resolve()
    if output.exists(): p.error('Destination exists. Use a new path (no overwrite)')
    manifest=read_json(args.manifest); audit=read_json(args.audit)
    if manifest['audit'] != audit: p.error('The two V6 references do not match')
    b.validate_audit(args.dataset_dir,audit) # hashes and raw sizes before ANY sampling
    output.mkdir(parents=True,mode=0o700)
    samples,moments,counts = b.collect(args.dataset_dir,audit,[0,1,2,3,4],'test',
                                       cap=manifest['cap'],val_cap=manifest['validation_cap'])
    plan = make_plan(manifest,audit,{'manifest':args.manifest,'audit':args.audit},samples,moments,output)
    plan_path=output/'bdg2_plan.json'
    with plan_path.open('x',encoding='utf-8') as f: json.dump(plan,f,indent=2,allow_nan=False)
    print('Validated source SHA256 and V6 sampling; created site-private bundles.')
    print('PLAN:',plan_path,'SHA256:',sha(plan_path))
    print('NOTICE: Preparation has read all the raw datasets; runtime isolation is separate.')

if __name__=='__main__':
    main()
