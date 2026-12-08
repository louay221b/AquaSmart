import os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_weight_smpc as s

class Test(unittest.TestCase):
    def test_reference_plan(self):
        ref=s.ROOT/'transfer_v13_weight'
        full=s.freeze(ref,True); pilot=s.freeze(ref,False)
        self.assertEqual(len(full['fits']),80); self.assertEqual(len(pilot['fits']),4)
        self.assertEqual(sum(len(f['selections']) for f in full['fits']),355)
        self.assertEqual(sum(f['config']['rounds'] for f in full['fits']),6400)
        self.assertEqual(len(full['reference_checkpoint_hashes']),16)
        self.assertTrue(all(f in full['fits'] for f in pilot['fits']))
        self.assertTrue(all(len(f['info']['donors'])==7 and f['info']['target'] not in f['info']['donors'] for f in full['fits']))
    @unittest.skipUnless(sys.platform=='linux','Linux socket test')
    def test_weight_mtls_replay(self):
        ref0=s.ROOT/'transfer_v13_weight'; fit=s.freeze(ref0,False)['fits'][0]
        # Use the real frozen configuration, seven donors, six features and
        # selected model families, but ONLY synthetic rows.
        st=s.v.Store(); rng=np.random.default_rng(5); info=fit['info']; i=info['fold']; target=info['target']; cut=s.w.FOLDS[i][1]; seed=fit['seed']; core=s.v.original_core()
        for j,n in enumerate([*info['donors'],target]):
            x=rng.normal(size=(24+j,6)); y=5+x@np.array([.2,-.1,.1,0,.3,.1])+rng.normal(0,.25,len(x)); st.add_train((cut,n),np.c_[x,y])
        x=rng.normal(size=(21,6)); y=5+x@np.array([.2,-.1,.1,0,.3,.1])+rng.normal(0,.25,len(x)); st.add_eval((i,'test',target),np.c_[x,y],np.array([f'2021-09-{j+1:02}' for j in range(len(x))]))
        g=s.v.fit_global(st,cut,info['donors'],seed,fit['config'],core); records=[]
        for cap,sel in fit['selections'].items():
            cap=int(cap); cc=s.w.candidates(st.prefix[(cut,target)][:cap],g,cap,core,seed,fit['config']); records.append(dict(cap=cap,seed=seed,rmse={fam:s.v.err(*cc[k],st.eval[(i,'test',target)],True)[0] for fam,k in sel.items()}))
        with tempfile.TemporaryDirectory() as tmp:
            ref=Path(tmp); (ref/'checkpoints').mkdir(); s.v.atomic(ref/'checkpoints'/f'fold{i}_{target}.json',dict(records=records))
            original=s.d.run_lab; isolated=os.environ.get('SECFED_TEST_ISOLATED')=='1'
            with patch.object(s.d,'run_lab',side_effect=lambda p,rows,prefix,m,timeout:original(p,rows,prefix,m,timeout,isolated=isolated)):
                r=s.compare(st,fit,ref,60)
            self.assertTrue(r['pass_equivalence']); self.assertEqual(len(r['secure']['rounds']),83); self.assertEqual(r['secure']['isolated'],isolated); self.assertEqual(len(r['plain_scores']),len(fit['selections'])); self.assertNotIn('weight',s.v.FOLDS)
            print('Synthetic 80-round weight replay: RMSE delta',r['secure_max_rmse_delta'],'parameter delta',r['max_round_parameter_delta'],flush=True)
if __name__=='__main__': unittest.main()
