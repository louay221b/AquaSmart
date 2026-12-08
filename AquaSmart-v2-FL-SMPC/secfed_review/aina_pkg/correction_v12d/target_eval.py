"""Target-only evaluation, no outbound model or calibration data to coordinator."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'correction_v12c'))
import run_v12c as v
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'SecFed_Digital_Twin_code'/'sims'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'sims'))
import rcore as core

def evaluate(prefix,m,g,p):
    out=[]
    for cap,sel in p['selections'].items():
        cap=int(cap); rows=prefix[:cap]
        if len(rows)!=cap: continue
        cc=v.candidates(rows,g,cap,core,p['seed'],p['config'],p['dataset']=='do'); out.append(dict(cap=cap,rmse={fam:v.err(*cc[k],m) for fam,k in sel.items()}))
    return out

def main():
    p=json.loads(Path('/public/plan.json').read_text()); s=json.loads(Path('/aggregate/server.json').read_text()); data=np.load('/input/target.npz',allow_pickle=False); g=(np.array(s['model']),(np.array(s['mean']),np.array(s['sd'])),s['label_mean'],s['donor_rmse']); m={'all':data['moment']}
    Path('/output/target.json').write_text(json.dumps(evaluate(data['prefix'],m,g,p),allow_nan=False))
    print('TARGET_NS',__import__('os').readlink('/proc/self/ns/mnt'),__import__('os').readlink('/proc/self/ns/pid'),flush=True)
if __name__=='__main__': main()
