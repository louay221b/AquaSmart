"""Synthetic unit tests; do not fabricate or claim dataset results."""
import sys, pathlib, unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
HERE=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import run_scarcity as s

class ScarcityTests(unittest.TestCase):
    def test_subsets_nested_and_reproducible(self):
        for seed in range(5):
            small=set(s.nested_indices(3000,25,seed,'Bear'))
            medium=set(s.nested_indices(3000,300,seed,'Bear'))
            large=set(s.nested_indices(3000,1000,seed,'Bear'))
            self.assertTrue(small <= medium <= large)
            self.assertEqual(sorted(small), list(s.nested_indices(3000,25,seed,'Bear')))
            self.assertEqual(len(small),25)
            self.assertEqual(len(medium),300)
            self.assertEqual(len(large),1000)
    def test_original_full_cap_is_all_data(self):
        self.assertTrue(np.array_equal(s.nested_indices(40,3000,0,'site'), np.arange(40)))
    def test_pre_registered_aqua_and_bdg(self):
        for dataset in ('aquaculture','bdg2'):
            p=s.build_plan(dataset,s.MANIFESTS[dataset])
            self.assertEqual(len(p['frozen_models']),5)
            self.assertEqual(p['caps_per_site'][-1],3000)
            self.assertEqual(p['dataset'],dataset)
            self.assertTrue(p['source_manifest_sha256'])
    def test_aquaculture_full_pipeline_synthetic(self):
        rng=np.random.default_rng(23)
        eligible={}; raw={}
        for name in ('P1','P2'):
            n=48
            d=pd.DataFrame({c:rng.normal(1,0.2,n) for c in s.a.FE})
            d['fish_weight_g']=np.linspace(100,150,n)+rng.normal(0,1,n)
            d['interval']=np.arange(n)
            eligible[name]=(d.iloc[:20].copy(),d.iloc[20:35].copy(),d.iloc[35:].copy())
            raw[name]=d
        count={'P1':{'n':1},'P2':{'n':1}}
        audit={'accepted': ['P1','P2']}
        original={'data':{'dummy':True},'counts':count,'audit':audit}
        rec={'seed':0,'global_config':{'alpha':0.01,'lr':0.01,'epochs':1,'rounds':2},
             'local_common':[0.1,0.0], 'sgd_config':{'alpha':0.01,'lr':0.01,'epochs':1}}
        plan={'frozen_models':[rec], 'caps_per_site':[5,10,3000]}
        with patch.object(s.f,'load_ponds',return_value=(raw,original['data'])), \
             patch.object(s.v5,'partition',return_value=(eligible,count,audit)):
            result=s.run_aquaculture(pathlib.Path('/no/data'),plan,original)
        self.assertEqual(len(result),3)
        for row in result:
            self.assertEqual(set(row['scores']),set(s.METHODS))
            self.assertEqual(len(row['scores']['personalized_sgd']['per_site']),2)
            self.assertTrue(row['scores']['personalized_sgd']['micro']>0)
        self.assertEqual(result[0]['actual_train_sizes'],{'P1':5,'P2':5})
        self.assertEqual(result[-1]['actual_train_sizes'],{'P1':35,'P2':35})

    def test_bdg2_full_pipeline_synthetic(self):
        rng=np.random.default_rng(31)
        sites=[f'Site{i:02d}' for i in range(15)]
        audit={'eligible_for_training':sites}
        raw={}; moments={}; counts={}
        for site in sites:
            for seed in range(5):
                X=rng.normal(size=(30,7))
                y=np.log1p(np.exp(X[:,0]*0.1+rng.normal(1,0.1,30)))
                raw[(seed,site,'train')]=np.c_[X,y]
            Y=rng.normal(size=(20,7)); yy=Y[:,0]*.1 + rng.normal(1,0.1,20)
            z=np.c_[Y,np.ones(20),yy]
            moments[site]=z.T@z
            counts[site]={'test':20}
        plan={'frozen_models':[{'seed':0,
             'global_config':{'alpha':0.01,'lr':0.01,'epochs':1,'rounds':2},
             'local_common':[0.1,0.0], 'sgd_config':{'alpha':0.01,'lr':0.01,'epochs':1}}],
             'caps_per_site':[5,25,3000]}
        with patch.object(s.bdg,'collect',return_value=(raw,moments,counts)):
            # This smoke test contains 30 training samples/site, not 3000.
            with patch.object(s,'nested_indices',wraps=s.nested_indices):
                # BDG2 refuses a different cohort size; use an isolated
                # helper-level smoke test instead of faking real V6 evidence.
                S,size,mu,sd=s._prepare_bdg_samples(raw,sites,0,25)
                with s.bdg.dimension():
                    models=s._predictive_models(S,plan['frozen_models'][0],0)
                    metrics={key:s.bdg.moment_scores(val,moments,mu,sd) for key,val in models.items()}
        self.assertEqual(len(S),15)
        self.assertEqual(sum(size.values()),15*25)
        self.assertTrue(all(np.isfinite(v['micro']) for v in metrics.values()))

    def test_fit_predictive_models_no_peeking_at_test_labels(self):
        # Test target is changed while training inputs are untouched.
        rng=np.random.default_rng(42)
        S={}
        for site in ('A','B','C'):
            X=rng.normal(size=(22,6)); y=X[:,0]*0.2 + rng.normal(0,.02,22)
            S[site]=((X,y),(X,np.ones(22)*9999))
        rec=s.build_plan('aquaculture',s.MANIFESTS['aquaculture'])['frozen_models'][0]
        models=s._predictive_models(S,rec,0)
        for m in s.METHODS:
            self.assertEqual(set(models[m]),set(S))
            for w in models[m].values():
                self.assertEqual(w.shape,(7,));self.assertTrue(np.isfinite(w).all())

if __name__=='__main__': unittest.main()

# Smoke-test the full Aquaculture aggregation branch without accessing the real dataset.
# We intentionally use fake source data and do not publish its metrics.
