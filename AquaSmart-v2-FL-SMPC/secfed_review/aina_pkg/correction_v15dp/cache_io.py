import hashlib,pickle
from pathlib import Path
import numpy as np
import pandas as pd
REF=Path(__file__).resolve().parent/"reference"
def load_cache(path):
    good,data=pickle.load(path.open('rb')); cov=pd.read_csv(REF/'cache_coverage.csv'); sites=sorted(cov.site.unique())
    if list(good)!=sites or len(cov)!=360 or cov.duplicated(['site','month']).any(): raise ValueError('Cache sites mismatch')
    for row in cov.itertuples():
        a=data[row.site,int(row.month)-1]
        if a.shape!=(row.rows,8) or not np.isfinite(a).all() or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=row.array_sha256: raise ValueError(f'Cache mismatch: {row.site} month {row.month}')
    return good,data
def pack(data,s,months): return np.vstack([np.c_[data[s,m],np.full(len(data[s,m]),m)] for m in months])
