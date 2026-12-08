import os,sys,tempfile,unittest
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from data import prepare,sha
from model import raw,standardized,rmse,scaler,release,dynamic,cold,transformed,shift,labels_stats,tuned,solve,ALPHA,R,E
from reference_ss_math import plain,design
from reference_ss_eval import evaluate
from run_v15e import plan,stats
class Tests(unittest.TestCase):
    def fixture(self):
        rg=np.random.default_rng(7); sites=['A','B','C','T']; d={}
        for i,s in enumerate(sites):
            for m in range(24):
                x=rg.normal(size=(125,7))+i*.2; y=5+x@np.arange(7)*.1+rg.normal(size=125)*(1+i*.2)+m*.02; d[s,m]=np.c_[x,y]
        return sites,d,{k:raw(v) for k,v in d.items()}
    def test_loader_no_sampling(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp); ts=pd.date_range('2016-01-01','2017-12-31 23:00',freq='h'); pd.DataFrame({'timestamp':ts,**{f'b{i}':2. for i in range(4)}}).to_csv(p/'electricity.csv',index=False); pd.DataFrame({'building_id':[f'b{i}' for i in range(4)],'site_id':['A']*4,'sqm':[50]*4}).to_csv(p/'metadata.csv',index=False); pd.DataFrame({'timestamp':ts,'site_id':'A','airTemperature':20.,'dewTemperature':10.,'windSpeed':1.}).to_csv(p/'weather.csv',index=False); cov,a=prepare(p,p/'work',['A']); self.assertEqual(sum(r['rows'] for r in cov),4*len(ts)); self.assertGreater(min(r['rows'] for r in cov),1500); self.assertEqual(a['A']['retained'],4*len(ts)); self.assertEqual(len(cov),24)
    def test_moments(self):
        _,d,h=self.fixture(); a=d['A',0]; mu,sd=scaler(h['A',0]); z=design(a,mu,sd); w=np.arange(8)*.1; H=standardized(h['A',0],mu,sd); self.assertAlmostEqual(rmse(H,w),np.sqrt(np.mean((z@w-a[:,7])**2)),12)
        f,off=shift('variance_1.5',5,w); self.assertAlmostEqual(rmse(transformed(H,f,off),w),np.sqrt(np.mean((z@w-(f*a[:,7]+z@off))**2)),12)
    def test_reference_math(self):
        sites,d,h=self.fixture(); hp,st=release(d,h,sites[:-1],list(range(12))); rows={s:np.vstack([np.c_[d[s,m],np.full(len(d[s,m]),m)] for m in range(12)]) for s in sites[:-1]}; orig=plain(rows)
        for k in hp: np.testing.assert_allclose(hp[k],orig[k],rtol=1e-9,atol=1e-8)
        tar=np.vstack([np.c_[d['T',m],np.full(len(d['T',m]),m)] for m in range(12,24)]); a=evaluate(tar,orig,dict(target='T',target_index=3,seeds=[0])); b=dynamic(d,h,'T',list(range(12,24)),hp,[0],3,scenarios=('none','abrupt_0.3','abrupt_1'),extra=False)
        for k,v in zip(('rmse','monitor','cover'),b):
            got=pd.DataFrame(v); got['delta']=got.scenario.map({'none':0.,'abrupt_0.3':.3,'abrupt_1':1.}); ref=pd.DataFrame(a[k]); keys=['target','seed','nlab','delta','month','method' if k=='rmse' else 'variant']; got=got.set_index(keys).sort_index(); ref=ref.set_index(keys).sort_index(); self.assertTrue(got.index.equals(ref.index));
            for col in {'rmse':['rmse'],'monitor':['z','alarm'],'cover':['width','cover']}[k]: np.testing.assert_allclose(got[col].to_numpy(float),ref[col].to_numpy(float),atol=1e-7,rtol=0)
        self.assertEqual(len(cold(d,h,'T',list(range(12)),list(range(12,24)),hp,st,[0])),46)
    def test_tuned_loo(self):
        _,d,_=self.fixture(); a=d['T',0][:20]; z=design(a,a[:,:7].mean(0),a[:,:7].std(0)); y=a[:,7]; from model import GRID
        losses=[]
        for val in GRID:
            es=[]
            for i in range(len(y)):
                mask=np.arange(len(y))!=i; w=solve(labels_stats(z[mask],y[mask]),val); es.append((z[i]@w-y[i])**2)
            losses.append(np.mean(es))
        np.testing.assert_allclose(tuned(z,y),solve(labels_stats(z,y),GRID[np.argmin(losses)]))
    def test_plan(self):
        self.assertEqual(len(plan(True)['targets']),15); self.assertEqual(len(plan(False)['targets']),2)
        for f in plan(True)['folds']: self.assertLess(max(f['train']),min(f['test']))
        a=pd.DataFrame([dict(mode='x',target=s,method=k,rmse=v) for s in ('a','b') for k,v in [('P',1.),('B',2.)]]); r=stats(a,['mode'],'method','P',['B']); self.assertEqual(r[0]['wins'],2); self.assertAlmostEqual(r[0]['relative_gain'],.5)
if __name__=='__main__': unittest.main()
