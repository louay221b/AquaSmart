import sys, unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_v12c as v

class TinyCore:
    P=3
    @staticmethod
    def pred(w,x): return x@w[:-1]+w[-1]
    @staticmethod
    def local_train(x,y,w,a,rng,epochs,lr):
        z=np.c_[x,np.ones(len(x))]; w=w.copy()
        for _ in range(epochs): w-=lr*(2*z.T@(z@w-y)/len(y)+2*a*np.r_[w[:-1],0])
        return w
    @staticmethod
    def fedavg(sites,names,a,seed,T,lr,epochs,mode):
        gen=np.random.default_rng(seed); w=np.zeros(TinyCore.P); N=sum(len(sites[n][0][1]) for n in names)
        for _ in range(T):
            w=sum(len(sites[n][0][1])/N*TinyCore.local_train(*sites[n][0],w,a,gen,epochs,lr) for n in names)
        return {'w':w}

def synthetic():
    st=v.Store(); gen=np.random.default_rng(90); names=['A','B','C','D']
    for n in names:
        for cut in sorted({a for f in v.FOLDS['bdg2'] for a in f[:2]}):
            x=gen.normal(size=(120,2)); y=2*x[:,0]-x[:,1]+gen.normal(size=120)*.2
            st.add_train((cut,n),np.c_[x,y])
        for i in range(2):
            for label in ('val','test'):
                x=gen.normal(size=(120,2)); y=2*x[:,0]-x[:,1]+gen.normal(size=120)*.2
                days=np.repeat(pd.date_range('2017-01-01',periods=30).strftime('%Y-%m-%d').to_numpy(),4)
                st.add_eval((i,label,n),np.c_[x,y],days)
    return st,names

class V12C(unittest.TestCase):
    def test_moment_matches_direct(self):
        gen=np.random.default_rng(1); rows=gen.normal(size=(100,4)); sc=v.scaler(rows[:,:-1]); x,y=v.xy(rows,sc); w=v.ridge(x,y,.1)
        m=v.moments(rows,np.repeat(['2021-01-01','2021-01-02'],50)); direct=np.sqrt(np.mean((TinyCore.pred(w,x)-y)**2))
        self.assertAlmostEqual(v.err(w,sc,m),direct,12); val,days=v.err(w,sc,m,True); self.assertAlmostEqual(val,direct,12); self.assertEqual(sum(a[1] for a in days.values()),100)
    def test_constant_scaler_and_regularization(self):
        x=np.ones((5,2)); y=np.arange(5.); sc=v.scaler(x); self.assertTrue(np.all(sc[1]==1)); w=np.array([2.,3.,4.]); ans=v.ridge(x-sc[0],y,.1,w,1e8); np.testing.assert_allclose(ans,w,atol=1e-7)
    def test_reservoir_bounded_and_deterministic(self):
        a=v.Reservoir(2,20); b=v.Reservoir(2,20); x=np.arange(500).reshape(100,5)
        for part in np.array_split(x,7): a.add(part); b.add(part)
        np.testing.assert_array_equal(a.result(4),b.result(4)); self.assertEqual(a.result(4).shape,(20,5))
    def test_target_excluded_from_tuning(self):
        st,names=synthetic(); info=v.coverage(st,'bdg2',names)[0]; self.assertNotIn(info['target'],info['donors']); self.assertNotIn(info['target'],info['proxies']); self.assertTrue(info['eligible'])
        i=info['fold']; inner=v.FOLDS['bdg2'][i][0]; args=(st,i,inner,info['target'],info['donors'],info['proxies'],TinyCore,False,{})
        p=v.tune(*args)
        target=info['target']; st.prefix[(inner,target)][:]=99999; st.eval[(i,'test',target)]={}; st.eval[(i,'val',target)]={}
        for s in v.SEEDS: st.train[(inner,target,s)]=np.full((120,3),99999.)
        q=v.tune(*args[:-1],{}); self.assertEqual(p,q)
    def test_outer_test_never_selects(self):
        st,names=synthetic(); info=v.coverage(st,'bdg2',names)[0]; r=v.evaluate_target(st,'bdg2',info,TinyCore,{})
        self.assertEqual(len(r['records']),30); self.assertTrue(all('local_ridge' not in z['rmse'] for z in r['records'] if z['cap']==0))
        st.eval[(0,'test',info['target'])]={k:a*2 for k,a in st.eval[(0,'test',info['target'])].items()}; r2=v.evaluate_target(st,'bdg2',info,TinyCore,{})
        self.assertEqual(r['tuning'],r2['tuning']); self.assertEqual([z['selection'] for z in r['records']],[z['selection'] for z in r2['records']])
        self.assertEqual(len(v.summarize(r['records'])),6); ci=v.bootstrap(r['records'],draws=20,block=7); self.assertTrue(ci); self.assertTrue(all(a['low']<=a['high'] for a in ci))
    def test_do_persistence_and_zero_shot(self):
        w=np.ones(7); sc=(np.zeros(6),np.ones(6)); g=(w,sc,0.,1.); c=v.candidates(np.empty((0,7)),g,0,TinyCore,0,v.GLOBALS[0],True); self.assertEqual(set(c),{'fed_global','donor_mean','persistence'}); self.assertTrue(np.all(c['persistence'][0]==0))
    def test_bdg_stream_calendar_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); days=['2016-01-01','2016-06-28','2016-06-29','2016-07-01','2016-12-29','2016-12-30','2017-01-01','2017-06-28','2017-06-29','2017-07-01','2017-12-31']; pd.DataFrame({'building_id':['b'],'site_id':['A'],'sqm':[10]}).to_csv(p/'metadata.csv',index=False)
            pd.DataFrame({'timestamp':days,'b':np.arange(len(days))+1}).to_csv(p/'electricity.csv',index=False)
            pd.DataFrame({'timestamp':days,'site_id':'A','airTemperature':10,'dewTemperature':5,'windSpeed':1}).to_csv(p/'weather.csv',index=False)
            data={n:{'bytes':(p/(n+'.csv')).stat().st_size,'sha256':v.sha(p/(n+'.csv'))} for n in ('metadata','electricity','weather')}; source=p/'manifest.json'; source.write_text(json.dumps({'audit':{'data':data,'eligible_for_training':['A'],'sites':{'A':{'partitions':{'test':{'valid_rows':2}}}}}}))
            with patch.object(v,'sources',return_value=source): st=v.load_bdg(p)
            self.assertEqual(st.n[('2016-07-01','A')],2); self.assertEqual(v.count(st.eval[(0,'val','A')]),2); self.assertEqual(v.count(st.eval[(0,'test','A')]),2); self.assertEqual(v.count(st.eval[(1,'test','A')]),2)
            self.assertAlmostEqual(st.prefix[('2016-07-01','A')][-1,-1],np.log1p(2))
            (p/'electricity.csv').write_text('changed')
            with patch.object(v,'sources',return_value=source), self.assertRaises(ValueError): v.load_bdg(p)
    def test_do_calendar_and_nonoverlap(self):
        # Source loader test uses exact original replay code, with a synthetic hourly source.
        sys.path.insert(0,str(v.TWIN/'correction_v11')); import pond_twin
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); ts=pd.date_range('2021-07-01','2021-08-20',freq='h'); h=pd.DataFrame({'oxygen':5+np.sin(np.arange(len(ts))/10),'temperature':20},index=ts); cut='2021-08-10'; counts=[len(pond_twin.replay(part)[1]) for part in (h.loc[h.index<pd.Timestamp(cut)],h.loc[h.index>pd.Timestamp(cut)])]; source=p/'plan.json'; source.write_text(json.dumps({'cut2':cut,'sites':{'A':{'train':counts[0],'test':counts[1]}}}))
            with patch.object(v,'sources',return_value=source),patch.object(pond_twin,'hourly_readings',return_value=h): st=v.load_do(p)
            self.assertEqual(v.count(st.eval[(1,'test','A')]),counts[1]); self.assertLess(v.count(st.nonoverlap[(1,'A')]),counts[1]); self.assertEqual(st.n[(cut,'A')],counts[0])

if __name__=='__main__': unittest.main()
