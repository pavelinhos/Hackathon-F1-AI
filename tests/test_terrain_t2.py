"""Behavioral checks for relative-height T2; no real-model improvement is assumed."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'train'))
import terrain_t2 as t2
from test_terrain_t1 import synthetic_artifacts

torch.set_num_threads(1)


def config_for_tests(original):
    config=json.loads(json.dumps(t2.DEFAULTS))
    config.update(original)
    return config


class TerrainT2Tests(unittest.TestCase):
    def test_relative_height_matches_explicit_neighborhood_and_has_no_label_input(self):
        z=np.arange(49,dtype=np.float32).reshape(7,7)
        z[3,3]+=100
        lat=np.linspace(-10,-9,7);lon=np.linspace(-78,-77,7)
        normalized,raw,info=t2.terrain_features(z,lat,lon)
        padded=np.pad(z.astype(np.float64),2,mode='reflect')
        expected=np.empty(z.shape)
        for r in range(7):
            for c in range(7):expected[r,c]=z[r,c]-padded[r:r+5,c:c+5].mean()
        np.testing.assert_allclose(raw[2],expected,atol=1e-5)
        self.assertGreater(raw[2,3,3],0)
        self.assertEqual(info['units'],['m/m','m/m','m'])
        self.assertEqual(info['relative_height']['boundary'],'reflect')
        self.assertEqual(normalized.shape,(3,7,7))
        self.assertAlmostEqual(float(normalized[2].mean()),0,places=6)
        self.assertAlmostEqual(float(normalized[2].std()),1,places=6)
        flat,_,_=t2.terrain_features(np.ones(z.shape),lat,lon)
        np.testing.assert_allclose(flat,0,atol=1e-8)
        with self.assertRaises(ValueError):t2.terrain_features(z,lat,lon,window=3)

    def test_gradient_channels_unchanged_and_relative_height_invariant_to_vertical_offset(self):
        rng=np.random.default_rng(4);z=rng.normal(1500,200,(7,7))
        lat=np.linspace(-10,-9,7);lon=np.linspace(-78,-77,7)
        n,raw,_=t2.terrain_features(z,lat,lon)
        ng,rg,_=t2.terrain_gradients(z,lat,lon)
        np.testing.assert_array_equal(n[:2],ng)
        np.testing.assert_array_equal(raw[:2],rg)
        shifted,shifted_raw,_=t2.terrain_features(z+1000,lat,lon)
        np.testing.assert_allclose(n,shifted,rtol=0,atol=1e-6)
        np.testing.assert_allclose(raw,shifted_raw,rtol=0,atol=1e-6)

    def model_fixture(self):
        dem=np.arange(9,dtype=np.float32).reshape(3,3)
        maps=np.random.default_rng(3).normal(0,1,(3,3,3)).astype(np.float32)
        grid=np.zeros((1,3,3,2),dtype=np.float32)
        baseline=t2.WindNet(grid,dem,maps)
        state=baseline.state_dict()
        t1=t2.initialize_from_baseline(t2.WindNet(grid,dem,maps,2),state)
        t2_model=t2.initialize_from_baseline(t2.WindNet(grid,dem,maps,3),state)
        return baseline,t1,t2_model

    def test_initial_equivalence_parameter_count_and_t1_ignores_third_map(self):
        base,t1,model=self.model_fixture()
        w=np.random.default_rng(1).normal(0,1,(2,3,17,13,4)).astype(np.float32)
        x=torch.as_tensor(w);h=torch.tensor([0.,12.])
        with torch.no_grad():
            expected=base(x,h)
            self.assertTrue(torch.equal(t1(x,h),expected))
            self.assertTrue(torch.equal(model(x,h),expected))
            t1.gradients[:,2]+=1000
            self.assertTrue(torch.equal(t1(x,h),expected))
        self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters()),1053)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),40523)
        self.assertTrue(all(n.startswith('dec_wind.') for n,p in model.named_parameters() if p.requires_grad))

    def test_training_updates_relative_height_weights_without_changing_rh_temperature(self):
        _,_,model=self.model_fixture()
        w=np.random.default_rng(2).normal(0,1,(4,3,17,13,4)).astype(np.float32)
        times=np.array(['2024061400','2024061401','2024061402','2024061403'])
        stats=dict(mu_x=torch.zeros(4),sd_x=torch.ones(4),CLIM=torch.zeros(24,3,3,4),ASD=torch.ones(4))
        before=t2.predict(model,w,times,stats,'cpu',4)
        target=before.copy();target[...,2:4]+=1
        config=json.loads(json.dumps(t2.DEFAULTS));config.update(epochs=1,batch_size=2,learning_rate=0.001)
        t2.fit_wind_head(model,w,target,times,stats,0,config,'cpu')
        after=t2.predict(model,w,times,stats,'cpu',4)
        np.testing.assert_array_equal(before[...,:2],after[...,:2])
        self.assertFalse(np.array_equal(before[...,2:4],after[...,2:4]))
        self.assertGreater(torch.count_nonzero(model.dec_wind[0].weight[:,75:]).item(),0)

    def test_gate_requires_advantage_over_matched_t1_too(self):
        times=np.array(['2024061600','2024061603','2024062400','2024062403'])
        truth=np.zeros((4,2,2,4));truth[...,:2]=[50,280]
        truth[...,2]=[[2,2],[10,10]];truth[...,3]=truth[...,2]*0.5
        baseline=truth.copy();baseline[...,:2]+=[1,0.1];baseline[...,2:4]*=0.6
        control=baseline.copy();control[...,2:4]=truth[...,2:4]*0.7
        t1=baseline.copy();t1[...,2:4]=truth[...,2:4]*0.8
        candidate=baseline.copy();candidate[...,2:4]=truth[...,2:4]*0.95
        config=json.loads(json.dumps(t2.DEFAULTS));config.update(min_times=1,min_extreme_points=1)
        yes,rows=t2.compare_predictions(baseline,control,t1,candidate,truth,times,np.zeros(truth.shape),6.,config)
        self.assertTrue(yes['accepted']);self.assertEqual(set(rows['model']),{'baseline','control','T1','T2'})
        no,_=t2.compare_predictions(baseline,control,candidate,candidate,truth,times,np.zeros(truth.shape),6.,config)
        self.assertFalse(no['accepted'])

    def test_pipeline_rejection_and_resume_preserve_sources(self):
        with tempfile.TemporaryDirectory() as td:
            data,artifacts,cfg=synthetic_artifacts(Path(td));cfg=config_for_tests(cfg)
            source_hashes={str(p):t2.sha256(p) for p in artifacts.rglob('*') if p.is_file()}
            result=t2.run_experiment(artifacts,data,cfg)
            self.assertFalse(result['summary']['accepted'])
            self.assertEqual(len(result['summary']['training_records']),9)
            self.assertFalse((result['output_dir']/'submission_T2_candidato.csv').exists())
            with np.load(result['output_dir']/'caracteristicas_DEM_T2.npz') as archive:
                self.assertEqual(archive['raw'].shape[0],3)
                self.assertEqual(archive['units'].tolist(),['m/m','m/m','m'])
            for p,digest in source_hashes.items():self.assertEqual(t2.sha256(p),digest)
            again=t2.run_experiment(artifacts,data,cfg)
            self.assertEqual(again['output_dir'],result['output_dir'])
            self.assertTrue(all(r['origin']=='reused' for r in again['summary']['training_records']))

    def test_pipeline_candidate_branch_with_mocked_acceptance_is_separate(self):
        with tempfile.TemporaryDirectory() as td:
            data,artifacts,cfg=synthetic_artifacts(Path(td));cfg=config_for_tests(cfg)
            digest=t2.sha256(artifacts/'submission.csv')
            real=t2.compare_predictions
            def accepted(*args,**kwargs):
                report,rows=real(*args,**kwargs);report.update(accepted=True,failed_checks=[]);return report,rows
            with patch.object(t2,'compare_predictions',side_effect=accepted):
                result=t2.run_experiment(artifacts,data,cfg)
            self.assertEqual(len(result['summary']['training_records']),12)
            self.assertTrue(result['summary']['exported_submission']['path'].endswith('submission_T2_candidato.csv'))
            self.assertEqual(t2.sha256(artifacts/'submission.csv'),digest)
            candidate=pd.read_csv(result['summary']['exported_submission']['path'])
            baseline=pd.read_csv(artifacts/'submission.csv')
            pd.testing.assert_frame_equal(candidate[['id','RH','T']],baseline[['id','RH','T']])

    def test_source_data_hashes_cannot_be_bypassed(self):
        with tempfile.TemporaryDirectory() as td:
            data,artifacts,cfg=synthetic_artifacts(Path(td));cfg=config_for_tests(cfg)
            with (data/'sample_submission.csv').open('a') as stream:stream.write('\n')
            with self.assertRaisesRegex(ValueError,'hashes'):t2.run_experiment(artifacts,data,cfg)
            self.assertFalse((artifacts/'experimentos_T2').exists())

    def test_standalone_notebook_matches_executed_source_and_configuration(self):
        notebook=json.loads((ROOT/'train/terrain_T2.ipynb').read_text(encoding='utf-8'))
        namespace={'__name__':'standalone_T2'}
        exec(''.join(notebook['cells'][1]['source']),namespace)
        self.assertEqual(namespace['T2_IMPLEMENTATION'],t2.implementation_source())
        self.assertEqual(namespace['T2_CODE_SHA256'],hashlib.sha256(namespace['T2_IMPLEMENTATION'].encode()).hexdigest())
        self.assertEqual(namespace['DEFAULTS']['relative_window'],5)
        self.assertIn('terrain_t2_relative_height5x5',namespace['PROTOCOL'])
        for c in notebook['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),'T2_notebook','exec')
        with tempfile.TemporaryDirectory() as td:
            regenerated=json.loads(t2.build_notebook(Path(td)/'new.ipynb').read_text(encoding='utf-8'))
            self.assertEqual([c['source'] for c in notebook['cells']],[c['source'] for c in regenerated['cells']])


if __name__=='__main__':unittest.main()
