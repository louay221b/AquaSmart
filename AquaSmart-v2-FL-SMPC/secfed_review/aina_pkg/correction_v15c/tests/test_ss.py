import os,sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from ss_math import plain
from ss_eval import evaluate
from ss_lab import run_lab
from ns_guard import verify_namespaces,wait_release
from run_v15c import plan,compare_frames,compare
class Tests(unittest.TestCase):
    def fixture(self):
        rg=np.random.default_rng(13)
        def make(months,offset):
            a=[]
            for m in months:
                x=rg.normal(size=(125,7)); y=5+x@np.arange(7)/10+rg.normal(size=125)*(1+offset/5)+m*.02
                a.append(np.c_[x,y,np.full(125,m)])
            return np.vstack(a)
        rows={f's{i}':make(range(12),i) for i in range(4)}; test=make(range(12,24),0); p=dict(target='target',target_index=0,seeds=[0],counts={k:len(v) for k,v in rows.items()},config={'rounds':5},dimension=7); return rows,test,p
    def test_plan(self):
        self.assertEqual(len(plan(True)['targets']),15); self.assertEqual(len(plan(True)['seeds']),5); self.assertEqual(len(plan(False)['targets']),2)
    def test_original_math(self):
        rows,test,p=self.fixture(); src=(Path(__file__).resolve().parents[1]/'reference/ss_twin_v2_original.txt').read_text(); src=src.replace("good, data = pickle.load(open('bdg2_cache.pkl', 'rb'));",'good, data = [], {};'); ns={'__name__':'reference'}; exec(compile(src,'reference','exec'),ns); ns['good']=list(rows)+['target']; ns['data']={(k,m):a[a[:,8]==m,:8] for k,a in rows.items() for m in range(12)}; ns['data'].update({('target',m):test[test[:,8]==m,:8] for m in range(12,24)}); hp=ns['release'](list(rows)); q=plain(rows)
        for k,l in [('mu','mean'),('sd','sd'),('thT','model'),('s2','noise'),('nu0','nu0')]: np.testing.assert_allclose(hp[k],q[l],atol=1e-10)
        np.testing.assert_allclose(np.diag(hp['Sig']),q['prior_diag'],atol=1e-10); np.testing.assert_allclose(np.diag(hp['Q']),q['drift_diag'],atol=1e-10)
        # original run restricted to the same target with donor list supplied explicitly
        ns['good']=['target']; ns['release']=lambda *args,**kw:hp; ns['SEEDS']=[0]; orig=ns['run']({},True); got=evaluate(test,q,p)
        for k,v in zip(['rmse','monitor','cover'],orig): self.assertTrue(compare_frames(got[k],v,k)['equivalent'])
    def test_mtls(self):
        rows,test,p=self.fixture(); q=plain(rows); q['target_scores']=evaluate(test,q,p); s=run_lab(p,rows,np.empty((0,9)),{'all':test},30,isolated=os.getenv('SECFED_TEST_ISOLATED')=='1'); self.assertEqual(s['tls_versions'],['TLSv1.3']); self.assertEqual(len(s['rounds']),5); self.assertTrue(compare(q,s,q['target_scores'])['equivalence'])
    def test_comparison(self):
        rows,test,p=self.fixture(); q=plain(rows); v=evaluate(test,q,p); self.assertTrue(compare_frames(v['rmse'],v['rmse'],'rmse')['equivalent']); w=[dict(x) for x in v['rmse']]; w[0]['rmse']+=.1; self.assertFalse(compare_frames(v['rmse'],w,'rmse')['equivalent'])
    def test_namespace_guard(self):
        ns={'coordinator':['mnt:[1]','pid:[11]'],'s0':['mnt:[2]','pid:[12]'],'target':['mnt:[3]','pid:[13]']}; host=['mnt:[4]','pid:[14]']
        verify_namespaces(ns,['s0'],host)
        for invalid in ({**ns,'target':ns['s0']},{**ns,'target':host},{**ns,'target':['bad','pid:[15]']},{k:v for k,v in ns.items() if k!='target'}):
            with self.assertRaises(ValueError): verify_namespaces(invalid,['s0'],host)
    def test_namespace_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate=Path(tmp)/'ready'
            with self.assertRaises(TimeoutError): wait_release(.01,gate)
            gate.touch(); wait_release(.01,gate)
if __name__=='__main__': unittest.main()
