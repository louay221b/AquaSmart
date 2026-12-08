import sys,json,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'correction_v12c'))
import run_v12c as v

def evaluate_ridge(prefix,m,g,p):
    w,sc,_,_=g
    return {'rmse':v.err(w,sc,m),'test_rows':v.count(m)}

def main():
    p=json.loads(Path('/public/plan.json').read_text()); s=json.loads(Path('/aggregate/server.json').read_text()); data=np.load('/input/target.npz',allow_pickle=False)
    g=(np.array(s['model']),(np.array(s['mean']),np.array(s['sd'])),s['label_mean'],s['donor_rmse'])
    Path('/output/target.json').write_text(json.dumps(evaluate_ridge(data['prefix'],{'all':data['moment']},g,p),allow_nan=False))
    print('TARGET_NS',os.readlink('/proc/self/ns/mnt'),os.readlink('/proc/self/ns/pid'),flush=True)
if __name__=='__main__': main()
