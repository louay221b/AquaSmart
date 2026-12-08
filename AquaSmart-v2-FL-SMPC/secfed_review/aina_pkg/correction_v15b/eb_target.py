import json,os
from pathlib import Path
import numpy as np
from eb_math import evaluate
if __name__=='__main__':
    s=json.loads(Path('/aggregate/server.json').read_text()); a=np.load('/input/target.npz',allow_pickle=False); Path('/output/target.json').write_text(json.dumps(evaluate(a['prefix'],a['moment'],s),allow_nan=False)); print('TARGET_NS',os.readlink('/proc/self/ns/mnt'),os.readlink('/proc/self/ns/pid'),flush=True)
