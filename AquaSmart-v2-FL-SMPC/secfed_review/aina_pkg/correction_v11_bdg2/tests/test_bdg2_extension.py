"""Synthetic regression tests. These are not the real 15-site V11-BDG2 results."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bdg2_settings import DIM, STATS_DIM, MODEL_DIM, VERSION, read_json, sha, plan_for_seed
from bdg2_learning import feature_moments,normalizer,normalize_train,local_step,personalize,site_sse,test_contribution,decode_metrics,load_bundle,r

class BDG2Tests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(77)
        self.sites=['Bear','Bobcat','Bull']
        self.trains={n:np.c_[rng.normal(size=(31+i*3,DIM)),rng.normal(size=31+i*3)]
                     for i,n in enumerate(self.sites)}
        self.mu=np.mean(np.vstack([q[:,:DIM] for q in self.trains.values()]),axis=0)
        self.sd=np.std(np.vstack([q[:,:DIM] for q in self.trains.values()]),axis=0)
        self.scaler=(self.mu,self.sd)
    def test_feature_scaler_matches_pooled(self):
        count=sum(len(q) for q in self.trains.values())
        stats=np.sum([feature_moments(q,count) for q in self.trains.values()],axis=0)
        mu,sd=normalizer(stats)
        np.testing.assert_allclose(mu,self.mu,rtol=0,atol=1e-14)
        np.testing.assert_allclose(sd,self.sd,rtol=0,atol=1e-14)
    def test_all_local_steps_reproduce_plain_fedavg_seed_stream(self):
        counts={n:len(q) for n,q in self.trains.items()}
        prepared={n:normalize_train(q,self.scaler) for n,q in self.trains.items()}
        conf={'alpha':0.001,'epochs':2,'lr':0.05}
        w=np.zeros(MODEL_DIM)
        virtual={n:local_step(prepared[n],n,counts,w,conf,np.random.default_rng(13)) for n in self.sites}
        direct_rng=np.random.default_rng(13)
        baseline={n:r.local_train(*prepared[n],w,conf['alpha'],direct_rng,epochs=2,lr=0.05)*counts[n]/sum(counts.values())
                  for n in self.sites}
        for n in self.sites:
            np.testing.assert_allclose(virtual[n],baseline[n],atol=1e-15,rtol=1e-14)
    def test_sufficient_stats_scores_match_full_row_predictions(self):
        rng=np.random.default_rng(123)
        X=rng.normal(size=(145,DIM)); y=np.log1p(np.exp(rng.normal(size=145)))
        M=np.c_[X,np.ones(len(X)),y].T@np.c_[X,np.ones(len(X)),y]
        w=rng.normal(size=MODEL_DIM)
        err=site_sse(M,w,self.scaler)
        zz=(X-self.mu)/self.sd
        np.testing.assert_allclose(err,np.square(zz@w[:-1]+w[-1]-y).sum(),rtol=1e-10,atol=1e-9)
        contrib=test_contribution(M,w,w,self.scaler,1,len(y))
        metrics=decode_metrics(contrib)
        self.assertAlmostEqual(metrics['global']['micro'],np.sqrt(err/len(y)),places=9)
        self.assertAlmostEqual(metrics['global']['macro'],np.sqrt(err/len(y)),places=9)
    def test_bundle_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'Bear.npz'
            train=self.trains['Bear'];moments=np.eye(DIM+2);moments[DIM,DIM]=7
            np.savez_compressed(p,train=train,test_moments=moments)
            plan={'sites':{'Bear':{'train':len(train),'test':7}}};run={'bundle_sha256':{'Bear':sha(p)}}
            x,M=load_bundle(p,plan,run,'Bear')
            self.assertEqual(x.shape,train.shape)
            with p.open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):load_bundle(p,plan,run,'Bear')
    def test_production_manifest_is_unchanged(self):
        m=read_json(ROOT/'references/v6_bdg2_manifest.json')
        self.assertEqual(len(m['audit']['eligible_for_training']),15)
        self.assertEqual(m['seeds'],[0,1,2,3,4])
        self.assertTrue(all('sgd_config' in x and 'global_config' in x for x in m['runs']))
        self.assertEqual(m['cap'],3000)

if __name__=='__main__':unittest.main()
