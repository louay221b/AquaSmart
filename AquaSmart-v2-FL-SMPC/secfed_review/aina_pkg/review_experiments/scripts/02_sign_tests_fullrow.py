"""Exact two-sided site sign tests with Holm correction on full-row win counts (evidence/v15/E/dynamic_paired.csv and cold_paired.csv, mode=full; counts transcribed in the script).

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

# ---- recorded cell 3, part (b) ----
import numpy as np, pandas as pd
from scipy.stats import binomtest
# (b) exact two-sided sign tests on site wins out of 15 (wins column of evidence/v15/E/dynamic_paired.csv and cold_paired.csv, mode=full)
dyn = [  # origin, scenario, labels, best conventional baseline, wins vs it, wins vs Q=0
 ('F1','none',20,'Proximal tuned W99',10,1),('F1','none',100,'Local tuned W99',9,2),
 ('F1','abrupt_0.3',20,'Proximal tuned W99',12,9),('F1','abrupt_0.3',100,'Proximal tuned W3',14,14),
 ('F1','abrupt_1',20,'Proximal tuned W3',15,15),('F1','abrupt_1',100,'Local tuned W3',15,15),
 ('F1','ramp_1',20,'Proximal tuned W3',15,15),('F1','ramp_1',100,'Local ridge, last month',15,15),
 ('F1','recurrent_1',20,'Proximal tuned W99',6,0),('F1','recurrent_1',100,'Proximal tuned W99',2,0),
 ('F1','variance_1.5',20,'Proximal tuned W99',10,2),('F1','variance_1.5',100,'Local tuned W99',12,6),
 ('F2','none',20,'Proximal tuned W99',9,3),('F2','none',100,'Local tuned W99',12,3),
 ('F2','abrupt_0.3',20,'Proximal tuned W99',12,8),('F2','abrupt_0.3',100,'Proximal tuned W3',13,15),
 ('F2','abrupt_1',20,'Proximal tuned W3',14,15),('F2','abrupt_1',100,'Local ridge, last month',14,15),
 ('F2','ramp_1',20,'Proximal tuned W3',14,15),('F2','ramp_1',100,'Local tuned W3',15,15),
 ('F2','recurrent_1',20,'Proximal tuned W99',10,6),('F2','recurrent_1',100,'Proximal tuned W99',13,9),
 ('F2','variance_1.5',20,'Proximal tuned W99',10,4),('F2','variance_1.5',100,'Local tuned W99',13,4)]
cold = [('F1',5,11,14,8),('F1',10,9,14,8),('F1',20,11,14,10),('F1',50,10,14,12),('F1',100,11,14,14),
        ('F2',5,13,14,6),('F2',10,11,14,7),('F2',20,12,14,11),('F2',50,11,14,12),('F2',100,11,14,13)]  # EB-diag wins vs proximal tuned, local ridge tuned, regional ridge
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj
d = pd.DataFrame(dyn, columns=['origin','scenario','labels','best_baseline','wins_best','wins_q0'])
for c in ['best','q0']:
    d['p_'+c] = [binomtest(int(w), 15, 0.5).pvalue for w in d['wins_'+c]]
    d['p_'+c+'_holm'] = holm(d['p_'+c])
c = pd.DataFrame(cold, columns=['origin','labels','wins_prox','wins_local','wins_regional'])
for k in ['prox','local','regional']:
    c['p_'+k] = [binomtest(int(w), 15, 0.5).pvalue for w in c['wins_'+k]]
    c['p_'+k+'_holm'] = holm(c['p_'+k])
import os; os.makedirs('tests', exist_ok=True)
d.to_csv('tests/sign_tests_dynamic.csv', index=False); c.to_csv('tests/sign_tests_coldstart.csv', index=False)
print(d[['origin','scenario','labels','wins_best','p_best_holm','wins_q0','p_q0_holm']].round(4).to_string(index=False))
print(c.round(4).to_string(index=False))
print('dynamic vs best: Holm<0.05 favourable', int(((d.p_best_holm<0.05)&(d.wins_best>7.5)).sum()), 'unfavourable', int(((d.p_best_holm<0.05)&(d.wins_best<7.5)).sum()))
print('dynamic vs Q=0: Holm<0.05 favourable', int(((d.p_q0_holm<0.05)&(d.wins_q0>7.5)).sum()), 'unfavourable', int(((d.p_q0_holm<0.05)&(d.wins_q0<7.5)).sum()))