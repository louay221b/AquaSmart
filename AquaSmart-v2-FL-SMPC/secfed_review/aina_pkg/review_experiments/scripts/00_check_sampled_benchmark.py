"""Load the sampled BDG2 cache and print the paper's sampled state-space benchmark table (reference ss2_rmse.csv).

Inputs (environment variables):
  SECFED_CACHE  sampled BDG2 cache (bdg2_cache.pkl), built by
                AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg/correction_v15a/original/bdg2_load.py
  SECFED_PKG    path to AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg (default: two folders above this script)
  SECFED_OUT    output folder (default: ./results)
"""
import os, sys
CACHE = os.path.abspath(os.environ.get('SECFED_CACHE', 'bdg2_cache.pkl'))
PKG = os.path.abspath(os.environ.get('SECFED_PKG', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
OUT = os.path.abspath(os.environ.get('SECFED_OUT', 'results'))
os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
SCRATCH = os.path.join(OUT, 'scratch'); os.makedirs(SCRATCH, exist_ok=True)
for _d in ('recovery', 'tests', 'baselines', 'dt_check', 'leakage'): os.makedirs(_d, exist_ok=True)

# ---- recorded cell 1 ----
import os, pickle, numpy as np, pandas as pd, shutil
good, data = pickle.load(open(CACHE,'rb'))
print(len(good), sum(len(data[(s,m)]) for s in good for m in range(24)))
df = pd.read_csv(os.path.join(PKG, 'correction_v15c', 'reference', 'ss2_rmse.csv'))
t = df.groupby(['delta','nlab','method']).rmse.mean().unstack(['delta','nlab'])
print(t.round(4).to_string())