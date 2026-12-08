import json,os
from pathlib import Path
import numpy as np
from ss_eval import evaluate
from ns_guard import wait_release
if __name__=='__main__':
    s=json.loads(Path('/aggregate/server.json').read_text()); p=json.loads(Path('/public/plan.json').read_text()); a=np.load('/input/target.npz',allow_pickle=False); Path('/output/target.json').write_text(json.dumps(evaluate(a['moment'],s,p),allow_nan=False)); print('TARGET_NS',os.readlink('/proc/self/ns/mnt'),os.readlink('/proc/self/ns/pid'),flush=True)
    wait_release(30)
