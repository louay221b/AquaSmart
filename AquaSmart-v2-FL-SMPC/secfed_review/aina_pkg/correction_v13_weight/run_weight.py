"""SecFed V13: weight-only V12C adaptation, no new FL algorithm."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
TWIN=ROOT/'SecFed_Digital_Twin_code'
sys.path.insert(0,str(ROOT/'correction_v12c')); import run_v12c as v
sys.path.insert(0,str(TWIN/'correction_v5')); import run_synchronized as v5
p=v5.f.load_ponds.__globals__
FE=tuple(p['FE']); TARGET=p['TARGET']
SOURCE=HERE/'v5_intervals_manifest.json'
FOLDS=(('2021-07-10','2021-07-20','2021-08-10'),('2021-07-20','2021-08-10',None))
CAPS=(0,5,10,15,20,30); SEEDS=tuple(range(5))
METHODS=('donor_mean','fed_global','local_mean','local_ridge','local_ridge_shared','fed_sgd','prox_fixed')
MIN_DONOR=10; MIN_VAL=5; MIN_TEST=5; MIN_PROXIES=2
# The original V5 configuration is a candidate, not automatically optimal for LOSO.
GLOBALS=tuple(v.GLOBALS)+(dict(alpha=.0001,lr=.1,epochs=5,rounds=80),)

def plan():
    ref=v.read(SOURCE)
    paths=[Path(__file__),SOURCE,ROOT/'correction_v12c/run_v12c.py']+[TWIN/n for n in ('correction_v1/protocol.py','correction_v1/run_corrected.py','correction_v2/run_personalized.py','correction_v3/run_adaptive.py','correction_v4/run_frozen.py','correction_v5/run_synchronized.py','sims/rcore.py')]
    return dict(protocol='secfed-v13-weight-rolling-1',dataset='weight',sites=sorted(ref['audit']['eligible']),features=list(FE),target='log1p(fish_weight_g)',folds=[list(f) for f in FOLDS],caps=list(CAPS),seeds=list(SEEDS),methods=list(METHODS),global_grid=list(GLOBALS),alphas=list(v.ALPHAS),sgd_grid=[list(a) for a in v.SGDS],lambda_grid=list(v.LAMBDAS),thresholds=dict(donor_train=MIN_DONOR,proxy_validation=MIN_VAL,target_test=MIN_TEST,donors=3,proxies=MIN_PROXIES),hashes={f.relative_to(ROOT).as_posix():v.sha(f) for f in paths},rules=['Original V5 CSV fingerprints, cleaning and partition must match. No new labels or interpolation.', 'Retrospective same-interval weight estimation, not future forecast or verified weight acquisition events.', 'Each interval is aggregated once; blocks crossing a calendar boundary are excluded from the relevant partition. Ordering by interval end. No test or future data in preprocessing.', 'Original eligible cohort of eight ponds; donor training >=10 intervals at inner and outer cutoffs; target test >=5. At least three donors, at least two validation proxies.', 'Outer target excluded from all donor tuning, fitting and scaling. All eligible proxy donors used; each pseudo-target excluded from its regional model. Proxy validation chronological; cap-specific tuning requires at least two proxies with enough inner labels.', 'First n chronological target intervals only; no extra target calibration labels. Missing caps reported; no duplication or padding. Zero-shot donor mean and FedAvg.', 'Existing V12C local/FL models only; no new selective or adaptive method. Fixed proximal lambda chosen over available positive caps by mean relative validation RMSE.', 'Global grid = V12C plus original V5 setting; all tuning seed 0, refit all five seeds. Fixed local and shared-normalization baselines; outer test used only for scoring.', 'All six interval-average features must be finite; no target-wide imputation. Original manifest reports no missing nitrate in original cohort; any unexpected nonfinite value stops.', 'Macro RMSE on log1p weight, with matched site/seed counts. Seeds are not independent sites; optional conditional calendar block bootstrap.'])

def interval_rows(df):
    a=df.groupby('interval',sort=False).agg({**{k:'mean' for k in FE},TARGET:'first','t':'max'}).sort_values('t',kind='stable')
    rows=np.c_[a[list(FE)].to_numpy(float),np.log1p(a[TARGET].to_numpy(float))]
    if not np.isfinite(rows).all(): raise ValueError('Nonfinite weight interval; inspect audit, no implicit imputation')
    return rows,a.t.dt.strftime('%Y-%m-%d').to_numpy()

def slice_blocks(df,start,end):
    b=df.groupby('block',sort=False).t.agg(['min','max']); keep=np.ones(len(b),dtype=bool)
    if start is not None: keep &= (b['min']>=pd.Timestamp(start)).to_numpy()
    if end is not None: keep &= (b['max']<pd.Timestamp(end)).to_numpy()
    return df[df.block.isin(b.index[keep])]

def load_weight(directory):
    ref=v.read(SOURCE); ponds,clean=v5.f.load_ponds(directory); parts,counts,audit=v5.partition(ponds)
    if clean!=ref['data'] or counts!=ref['counts'] or audit!=ref['audit']: raise ValueError('V5 CSV fingerprints, cleaning, cohort or calendar mismatch; do not substitute data')
    names=sorted(parts); st=v.Store(); detail={}; cuts=sorted({c for f in FOLDS for c in f[:2]})
    for n in names:
        df=ponds[n]; detail[n]={}
        for cut in cuts:
            rows,days=interval_rows(slice_blocks(df,None,cut)); st.add_train((cut,n),rows); detail[n][cut]=len(rows)
        for i,(inner,outer,end) in enumerate(FOLDS):
            for label,a,b in [('val',inner,outer),('test',outer,end)]:
                sub=slice_blocks(df,a,b); rows,days=interval_rows(sub); st.add_eval((i,label,n),rows,days)
                detail[n][f'fold{i}_{label}']=len(rows)
            # Prove full indivisible-block split for each fold.
            groups=[slice_blocks(df,None,inner),slice_blocks(df,inner,outer),slice_blocks(df,outer,end)]
            for j in range(3):
                for k in range(j+1,3):
                    if set(groups[j].interval)&set(groups[k].interval) or set(groups[j].block)&set(groups[k].block): raise ValueError('Overlapping weight blocks')
                    if len(groups[j]) and len(groups[k]) and groups[j].t.max()>=groups[k].t.min(): raise ValueError('Temporal overlap')
        expected=ref['audit']['sites'][n]
        if detail[n]['fold1_val']!=expected['inner_validation']['intervals'] or detail[n]['fold1_test']!=expected['test']['intervals'] or detail[n]['2021-07-20']!=expected['fit']['intervals']: raise ValueError('V5 count mismatch '+n)
    return st,dict(original_v5_verified=True,original_counts=counts,fold_counts=detail,original_cleaning=clean)

def coverage(st,names):
    out=[]
    for i,(inner,outer,end) in enumerate(FOLDS):
        mature=[n for n in names if min(st.n[(inner,n)],st.n[(outer,n)])>=MIN_DONOR]
        for n in names:
            donors=[p for p in mature if p!=n]; proxies=[p for p in donors if v.count(st.eval[(i,'val',p)])>=MIN_VAL]
            by_cap={str(cap):[p for p in proxies if st.n[(inner,p)]>=cap] for cap in CAPS}
            test=v.count(st.eval[(i,'test',n)]); train=st.n[(outer,n)]
            ok=len(donors)>=3 and len(proxies)>=MIN_PROXIES and test>=MIN_TEST
            caps=[cap for cap in CAPS if ok and train>=cap and len(by_cap[str(cap)])>=MIN_PROXIES]
            reasons={str(cap):(['target prefix too short'] if train<cap else [])+(['fewer than two eligible validation proxies'] if len(by_cap[str(cap)])<MIN_PROXIES else [])+(['target or donor coverage insufficient'] if not ok else []) for cap in CAPS if cap not in caps}
            out.append(dict(fold=i,target=n,donors=donors,proxies=proxies,proxies_by_cap=by_cap,inner_train=st.n[(inner,n)],outer_train=train,test_rows=test,eligible=ok,caps=caps,unavailable_caps=reasons))
    return out

def candidates(rows,g,cap,core,seed,config):
    # Identical V12C implementations; report only established non-selective methods.
    cc=v.candidates(rows,g,cap,core,seed,config,False)
    return {k:x for k,x in cc.items() if k.split(':')[0] in METHODS}

def tune(st,info,core,cache):
    i=info['fold']; inner=FOLDS[i][0]; donors=info['donors']; proxies=info['proxies']
    def model(proxy,j):
        dd=tuple(n for n in donors if n!=proxy); key=(inner,dd,j)
        if key not in cache: cache[key]=v.fit_global(st,inner,dd,0,GLOBALS[j],core)
        return cache[key]
    def val(proxy): return st.eval[(i,'val',proxy)]
    gs={j:float(np.mean([v.err(*model(proxy,j)[:2],val(proxy)) for proxy in proxies])) for j in range(len(GLOBALS))}
    j=v.choose(gs); conf=GLOBALS[j]; means={}
    for cap in CAPS:
        ps=info['proxies_by_cap'][str(cap)]
        if len(ps)<MIN_PROXIES: continue
        scores={}
        for proxy in ps:
            rows=st.prefix[(inner,proxy)][:cap]; g=model(proxy,j)
            for k,(w,sc) in candidates(rows,g,cap,core,0,conf).items(): scores.setdefault(k,[]).append(v.err(w,sc,val(proxy)))
        means[cap]={k:float(np.mean(a)) for k,a in scores.items() if len(a)==len(ps)}
    # Tune shared lambda on donor validation only, independent of target's available caps.
    pos=[m for cap,m in means.items() if cap>0]; fixed=None
    if pos:
        fixed=v.choose({f'prox_fixed:{l}':float(np.mean([m[f'prox_fixed:{l}']/max(m['fed_global'],1e-12) for m in pos])) for l in v.LAMBDAS})
    selections={}
    for cap,m in means.items():
        sel={}
        for fam in METHODS:
            if fam=='prox_fixed' and fixed in m: sel[fam]=fixed; continue
            s={k:x for k,x in m.items() if k==fam or k.startswith(fam+':')}
            if s: sel[fam]=v.choose(s)
        selections[cap]=sel
    return dict(config=conf,global_val=gs,validation_means=means,selections=selections,proxies=proxies)

def evaluate_target(st,info,core,cache):
    i=info['fold']; target=info['target']; outer=FOLDS[i][1]; tuning=tune(st,info,core,cache); config=tuning['config']; records=[]
    for seed in SEEDS:
        g=v.fit_global(st,outer,info['donors'],seed,config,core)
        for cap in info['caps']:
            rows=st.prefix[(outer,target)][:cap]; sel=tuning['selections'][cap]; cc=candidates(rows,g,cap,core,seed,config); scores={}; daily={}
            for fam,k in sel.items(): scores[fam],daily[fam]=v.err(*cc[k],st.eval[(i,'test',target)],True)
            records.append(dict(fold=i,target=target,seed=seed,cap=cap,test_rows=info['test_rows'],rmse=scores,daily=daily,selection=sel))
    return dict(info=info,tuning=tuning,records=records)

def summarize(records):
    out=[]
    for fold in (0,1,'all'):
        for cap in CAPS:
            rr=[r for r in records if r['cap']==cap and (fold=='all' or r['fold']==fold)]
            if not rr: continue
            row=dict(fold=fold,cap=cap,site_seed_pairs=len(rr),sites=len({r['target'] for r in rr}),site_fold_pairs=len({(r['target'],r['fold']) for r in rr}))
            for method in METHODS:
                a=[r['rmse'][method] for r in rr if method in r['rmse']]; row[method+'_rmse']=float(np.mean(a)) if len(a)==len(rr) else None
                for base in ('local_ridge','fed_global','donor_mean'):
                    pairs=[(r['rmse'][method],r['rmse'][base]) for r in rr if method in r['rmse'] and base in r['rmse']]
                    row[f'{method}_vs_{base}_wins']=sum(x<y for x,y in pairs) if len(pairs)==len(rr) else None
                    row[f'{method}_vs_{base}_gain_pct']=100*(1-np.mean([x for x,y in pairs])/np.mean([y for x,y in pairs])) if len(pairs)==len(rr) and np.mean([y for x,y in pairs])>0 else None
            out.append(row)
    return out

def bootstrap(records):
    # Reuse V12C's conditional joint calendar bootstrap without modifying its source.
    old=(v.CAPS,v.METHODS)
    try:
        v.CAPS=CAPS; v.METHODS=METHODS
        return v.bootstrap(records)
    finally: v.CAPS,v.METHODS=old

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--phase',choices=['freeze','audit','test'],required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--plan-sha256'); ap.add_argument('--accept-retrospective-test',action='store_true'); a=ap.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v13_weight_plan.json'; current=plan()
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        v.atomic(pp,current); print('FROZEN',pp,'SHA256:',v.sha(pp)); return
    if not a.dataset_dir or not a.plan_sha256 or v.sha(pp)!=a.plan_sha256 or v.read(pp)!=current: raise ValueError('Frozen plan mismatch or missing dataset')
    st,audit=load_weight(a.dataset_dir); infos=coverage(st,current['sites']); v.atomic(out/'weight_audit.json',audit); v.atomic(out/'coverage.json',infos)
    for i in infos: print('fold',i['fold'],i['target'],'train',i['outer_train'],'test',i['test_rows'],'donors',len(i['donors']),'caps',i['caps'],flush=True)
    if a.phase=='audit': return
    if not a.accept_retrospective_test: ap.error('requires --accept-retrospective-test')
    eligible=[i for i in infos if i['eligible']]; ck=out/'checkpoints'; ck.mkdir(exist_ok=True); records=[]; cache={}; core=v.original_core()
    if not eligible: raise ValueError('No eligible target; inspect coverage')
    for j,info in enumerate(eligible):
        cp=ck/f"fold{info['fold']}_{info['target']}.json"
        if cp.exists():
            r=v.read(cp)
            if r['plan_sha256']!=v.sha(pp) or r['info']!=info: raise ValueError('Stale checkpoint')
        else:
            r=evaluate_target(st,info,core,cache); r['plan_sha256']=v.sha(pp); v.atomic(cp,r)
        records+=r['records']; print(f"{j+1}/{len(eligible)} fold {info['fold']} {info['target']}: {len(r['records'])} scenarios",flush=True)
    if len(records)!=len({(r['fold'],r['target'],r['seed'],r['cap']) for r in records}): raise ValueError('Duplicate scenario')
    summary=summarize(records); ci=bootstrap(records); v.write_csv(out/'v13_weight_summary.csv',summary); v.write_csv(out/'v13_weight_bootstrap.csv',ci)
    v.atomic(out/'v13_weight_results.json',dict(protocol=current['protocol'],plan_sha256=v.sha(pp),coverage=infos,records=[{k:x for k,x in r.items() if k!='daily'} for r in records],summary=summary,bootstrap=ci)); print('SAVED',out,'scenarios',len(records),flush=True)
if __name__=='__main__': main()
