"""OFFLINE trusted oracle: compare 15-client V11-BDG2 against V6 plaintext.

This verifier reads every private site bundle and must NEVER run in the
coordinator service. Report numerical discrepancies, do not hide failures.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

from bdg2_settings import (
    BASE,HERE,DIM,MODEL_DIM,STATS_SCALE,plan_for_seed,read_json,sha,
)
from bdg2_learning import (
    r,load_bundle,feature_moments,normalizer,normalize_train,personalize,
    test_contribution,decode_metrics,
)
sys.path.insert(0,str(BASE/'correction_v11'))
from settings import SCALE,write_json


def maxdiff(a,b):
    return float(np.max(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float))))


def plaintext_step(prepared,plan,run,model,rng):
    counts={n:q['train'] for n,q in plan['sites'].items()}
    total=sum(counts.values());conf=run['global_config']
    return sum(((counts[name]/total)*r.local_train(
        *xy,model,conf['alpha'],rng,epochs=conf['epochs'],lr=conf['lr']))
        for name,xy in prepared.items())


def evaluate(result,plan,run,plan_hash,root,reference):
    names=tuple(plan['sites'])
    n_rounds=run['global_config']['rounds']
    if result['protocol'] != plan['protocol'] or result['plan_sha256']!=plan_hash or result['seed']!=run['seed']:
        raise ValueError('Result/plan/seed mismatch')
    if tuple(result['sites'])!=names or [q['round'] for q in result['rounds']]!=list(range(1,n_rounds+1)):
        raise ValueError('Incomplete or reordered client rounds')
    if any(q['n_masked_uploads']!=len(names) for q in [result['scaling'],*result['rounds'],result['evaluation']]):
        raise ValueError('Incomplete secure aggregation roster')
    all_data={name:load_bundle(root/'private'/f'seed{run["seed"]}'/f'{name}.npz',plan,run,name)
              for name in names}
    all_train={name:train for name,(train,_) in all_data.items()}
    all_moments={name:moment for name,(_,moment) in all_data.items()}
    total_train=sum(item['train'] for item in plan['sites'].values())
    total_test=sum(item['test'] for item in plan['sites'].values())
    exact_stats=np.sum([feature_moments(train,total_train) for train in all_train.values()],axis=0)
    stats_error=maxdiff(result['scaler'],exact_stats)
    scaler_secure=normalizer(np.asarray(result['scaler']))
    pooled=np.vstack([train[:,:DIM] for train in all_train.values()])
    mu,sd=pooled.mean(axis=0),pooled.std(axis=0)
    scaler_plain=mu,np.where(sd<1e-8,1.,sd)
    prepared_secure={name:normalize_train(train,scaler_secure) for name,train in all_train.items()}
    prepared_plain={name:normalize_train(train,scaler_plain) for name,train in all_train.items()}
    conf=run['global_config']
    old_P=r.P
    try:
        r.P=MODEL_DIM
        plain=r.fedavg({n:(xy,xy) for n,xy in prepared_plain.items()},names,conf['alpha'],run['seed'],
                       T=n_rounds,lr=conf['lr'],epochs=conf['epochs'],track=True)
    finally:
        r.P=old_P
    secure_rng=np.random.default_rng(run['seed'])
    input_model=np.zeros(MODEL_DIM)
    recs=[]
    for rec,expected_plain in zip(result['rounds'],plain['hist']):
        expected_step=plaintext_step(prepared_secure,plan,run,input_model,secure_rng)
        input_model=np.array(rec['model'])
        recs.append({'round':rec['round'],
                     'same_input_error_inf':maxdiff(input_model,expected_step),
                     'trajectory_error_inf':maxdiff(input_model,expected_plain)})

    def score_from_bundles(train_xy,scaler,model):
        return np.sum([test_contribution(
            all_moments[name],model,
            personalize(train_xy[name],name,names,model,run),scaler,len(names),total_test)
            for name in names],axis=0)
    got=np.asarray(result['aggregate_test_moments'],dtype=float)
    expected_secure_moments=score_from_bundles(prepared_secure,scaler_secure,input_model)
    test_moment_error=maxdiff(got,expected_secure_moments)
    quant_bound=len(names)/(2*SCALE)
    stats_bound=len(names)/(2*STATS_SCALE)
    step_error=max(q['same_input_error_inf'] for q in recs)
    for phase,e,bound in [('normalization',stats_error,stats_bound),
                          ('training',step_error,quant_bound),
                          ('evaluation',test_moment_error,quant_bound)]:
        if not np.isfinite(e) or e>bound+2e-12:
            raise AssertionError(f'{phase} failed secure-sum bound: {e} > {bound}')
    secure_scores=decode_metrics(got)
    plain_scores=decode_metrics(score_from_bundles(prepared_plain,scaler_plain,plain['w']))
    reference_run=next(q for q in reference['runs'] if q['seed']==run['seed'])
    compare={k:{'micro':abs(plain_scores[method]['micro']-reference_run['test'][name]['micro']),
                'macro':abs(plain_scores[method]['macro']-reference_run['test'][name]['macro']),
                'r2':abs(plain_scores[method]['r2']-reference_run['test'][name]['r2'])}
             for k,method,name in [('global','global','fedavg'),('personalized','personalized','personalized_sgd')]}
    max_ref=max(val for rec in compare.values() for val in rec.values())
    if max_ref>5e-5:
        raise AssertionError(f'Frozen V6 reproduction failed: {max_ref} > 5e-5')
    delta={name:{m:secure_scores[name][m]-plain_scores[name][m] for m in ('micro','macro','r2')}
           for name in secure_scores}
    times=[q['wall_sec'] for q in result['rounds']]
    bytes_=[q['frame_bytes'] for q in result['rounds']]
    return {
        'protocol':plan['protocol'],'seed':run['seed'],'sites':len(names),'rounds':n_rounds,
        'train_samples_total':total_train,'test_rows_total':total_test,
        'reference_v6_sha256':sha(HERE/'references/v6_bdg2_test.json'),
        'max_plaintext_reference_metric_difference':max_ref,
        'reference_metric_differences':compare,
        'max_secure_sum_step_error_inf':step_error,
        'max_secure_vs_plain_trajectory_inf':max(q['trajectory_error_inf'] for q in recs),
        'final_secure_vs_plain_trajectory_inf':recs[-1]['trajectory_error_inf'],
        'scaler_quantization_error_inf':stats_error,
        'test_quantization_error_inf':test_moment_error,
        'quantization_bound_model_inf':quant_bound,
        'quantization_bound_scaler_inf':stats_bound,
        'secure_metrics':secure_scores,'plaintext_metrics':plain_scores,
        'secure_minus_plaintext_metrics':delta,'round_comparison':recs,
        'application_frame_bytes_total':sum(bytes_)+result['scaling']['frame_bytes']+result['evaluation']['frame_bytes'],
        'mean_training_round_application_bytes':float(np.mean(bytes_)),
        'mean_training_round_wall_ms':float(1000*np.mean(times)),
        'p95_training_round_wall_ms':float(1000*np.percentile(times,95)),
        'scope':'Secure aggregation of 15 site-private training/model contributions under isolated client processes. '
                'Original V6 raw data centrally prepared into site shards by trusted lab; not private against that preparer.',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',required=True,type=Path)
    p.add_argument('--result',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if args.output.exists():p.error('Output already exists')
    res=read_json(args.result)
    plan,run,ph=plan_for_seed(args.prepared/'bdg2_plan.json',res['seed'])
    reference=read_json(HERE/'references/v6_bdg2_test.json')
    v=evaluate(res,plan,run,ph,args.prepared,reference)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,v)
    print(f'Verified {v["rounds"]} rounds against frozen V6. Saved: {args.output}')

if __name__=='__main__':main()
