"""T1 tests use synthetic checkpoints; none claim a gain on the real baseline."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'train'))
import terrain_t1 as t1

torch.set_num_threads(1)


def synthetic_artifacts(root):
    data_dir,artifacts = root/'data',root/'completo'
    data_dir.mkdir(); (artifacts/'modelos').mkdir(parents=True)
    earlier = pd.date_range('2024-06-14','2024-06-15 23:00',freq='h')
    later = pd.date_range('2024-06-16','2024-06-30 21:00',freq='3h')
    later = later[later.day!=22]
    ttr = np.array([t.strftime('%Y%m%d%H') for t in list(earlier)+list(later)])
    tte = np.array(['2024070200','2024070203'])
    rng = np.random.default_rng(123)
    xtr = rng.normal(0,1,(len(ttr),17,13,4)).astype(np.float32)
    xte = rng.normal(0,1,(len(tte),17,13,4)).astype(np.float32)
    dem = np.array([[100,400,250],[500,1200,700],[900,1500,2100]],dtype=np.float32)
    static = dict(dem=dem,wrf_lats=np.array([-10.2,-9.8,-9.4],dtype=np.float32),
                  wrf_lons=np.array([-78,-77.7,-77.4],dtype=np.float32),
                  gfs_lats=np.linspace(-7,-11,17,dtype=np.float32),
                  gfs_lons=np.linspace(-79,-76,13,dtype=np.float32),vars=np.array(t1.VARS))
    np.savez_compressed(data_dir/'static.npz',**static)
    wtr=t1.windows(xtr,ttr)
    wte=t1.windows(np.concatenate([xtr,xte]),np.concatenate([ttr,tte]))[len(ttr):]
    mask=ttr<'2024061600'; evaluation=~mask
    gradients,_,_=t1.terrain_gradients(dem,static['wrf_lats'],static['wrf_lons'])
    grid=t1.make_grid(static)
    clim=np.zeros((24,3,3,4),dtype=np.float32); clim[:]=[50,280,1,1]
    stats=dict(mu_x=torch.zeros(4),sd_x=torch.ones(4),CLIM=torch.from_numpy(clim),ASD=torch.ones(4))
    states,ensembles={},{}
    for stage in ['temporal','submission']:
        pred_times=ttr[evaluation] if stage=='temporal' else tte
        wind_windows=wtr[evaluation] if stage=='temporal' else wte
        predictions=[]
        for seed in t1.SEEDS:
            torch.manual_seed(seed+(100 if stage=='submission' else 0))
            model=t1.WindNet(grid,dem,gradients)
            states[(stage,seed)]={k:v.detach().clone() for k,v in model.state_dict().items()}
            p=t1.predict(model,wind_windows,pred_times,stats,'cpu',32)
            predictions.append(p)
            np.savez_compressed(artifacts/f'pred_{stage}_seed{seed}.npz',pred=p,times=pred_times,
                                variables=np.array(t1.VARS),units=np.array(['%','K','m/s','m/s']),
                                quick=False,stage=stage,seed=seed)
        ens=np.mean(predictions,axis=0,dtype=np.float64)
        ensembles[stage]=ens
        np.savez_compressed(artifacts/f'ensamble_{stage}_sin_recorte.npz',pred=ens,times=pred_times,
                            variables=np.array(t1.VARS),units=np.array(['%','K','m/s','m/s']),
                            quick=False,stage=stage,seeds=[0,1,2],weights=[1/3]*3,postprocessing='none')
    ytr=np.repeat(clim[:1],len(ttr),axis=0).copy()
    ytr[mask,...,2:4]+=rng.uniform(0,0.2,(int(mask.sum()),3,3,2))
    ytr[evaluation]=ensembles['temporal']+np.array([1,0.5,2,1],dtype=np.float32)
    np.savez_compressed(data_dir/'train.npz',X=xtr,Y=ytr,times=ttr)
    np.savez_compressed(data_dir/'test.npz',X=xte,times=tte)
    ids=[f'{t}_{r:02d}_{c:02d}' for t in tte for r in range(3) for c in range(3)][::-1]
    sample=pd.DataFrame({'id':ids,**{v:np.zeros(len(ids)) for v in t1.VARS}})
    sample.to_csv(data_dir/'sample_submission.csv',index=False)
    p=t1.submission_values(t1.physical_prediction(ensembles['submission']),tte,sample['id'])
    output=pd.DataFrame(p,columns=t1.VARS); output.insert(0,'id',ids)
    output.to_csv(artifacts/'submission.csv',index=False,float_format='%.3f')
    hashes={p.name:t1.sha256(p) for p in data_dir.iterdir()}
    for (stage,seed),state in states.items():
        m=mask if stage=='temporal' else np.ones(len(ttr),dtype=bool)
        spec=dict(protocol=t1.BASE_PROTOCOL,stage=stage,seed=seed,quick=False,
                  epochs=t1.BASE_EPOCHS[seed],schedule_epochs=25,batch_size=32,
                  max_lr=0.002,weight_decay=0.0001,architecture='split_wind',head_width=39,
                  n_train=int(m.sum()),train_sha256=hashes['train.npz'],static_sha256=hashes['static.npz'],
                  train_times_sha256=hashlib.sha256(''.join(ttr[m]).encode()).hexdigest())
        cache=dict(specification=spec,signature=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest(),
                   state_dict=state,normalization=stats)
        torch.save(cache,artifacts/'modelos'/f'{stage}_seed{seed}.pt')
    ref=clim[[int(t[-2:]) for t in ttr[evaluation]]]
    value,_=t1.score(t1.physical_prediction(ensembles['temporal']),ytr[evaluation],t1.rmse(ref,ytr[evaluation]))
    manifest=dict(protocol=t1.BASE_PROTOCOL,postprocessing='rh_clip_0_100_after_ensemble_v1',quick=False,
                  temporal_check_enabled=True,temporal_check={'score':value},seeds=[0,1,2],weights=[1/3]*3,
                  source_sha256=hashes,submission_sha256=t1.sha256(artifacts/'submission.csv'))
    t1.save_json(artifacts/'manifiesto.json',manifest)
    cfg=json.loads(json.dumps(t1.DEFAULTS))
    cfg.update(epochs=1,batch_size=32,predict_batch_size=32,min_extreme_points=1,min_score_gain=100.)
    return data_dir,artifacts,cfg


class TerrainTests(unittest.TestCase):
    def test_metric_gradient_axes_and_flat_terrain(self):
        lat=np.linspace(-10,-8,5); lon=np.linspace(-78,-76,6)
        r=6371000.; y=r*np.deg2rad(lat); x=r*np.deg2rad(lon)
        z=0.05*np.cos(np.deg2rad(-9))*x[None,:]+0.1*y[:,None]
        normalized,raw,info=t1.terrain_gradients(z,lat,lon)
        expected=0.05*np.cos(np.deg2rad(-9))/np.cos(np.deg2rad(lat))[:,None]
        np.testing.assert_allclose(raw[0],np.broadcast_to(expected,z.shape),atol=1e-7)
        np.testing.assert_allclose(raw[1],0.1,atol=1e-7)
        self.assertTrue(np.isfinite(normalized).all()); self.assertEqual(info['physical_units'],'m/m')
        flat,_,_=t1.terrain_gradients(np.ones(z.shape),lat,lon)
        np.testing.assert_allclose(flat,0,atol=1e-8)
        with self.assertRaises(ValueError): t1.terrain_gradients(z,lat[::-1],lon)

    def test_window_history_never_uses_future_and_fills_gaps(self):
        values=np.arange(4)[:,None]
        times=np.array(['2024060100','2024060101','2024060102','2024060105'])
        actual=t1.windows(values,times)[...,0]
        np.testing.assert_array_equal(actual,[[0,0,0],[1,0,1],[0,1,2],[3,3,3]])

    def model_fixture(self):
        grid=np.zeros((1,3,3,2),dtype=np.float32)
        dem=np.arange(9,dtype=np.float32).reshape(3,3)
        gradients=np.random.default_rng(7).normal(0,1,(2,3,3)).astype(np.float32)
        base=t1.WindNet(grid,dem,gradients)
        t1.initialize_from_baseline(base,base.state_dict())
        extra=t1.initialize_from_baseline(t1.WindNet(grid,dem,gradients,2),base.state_dict())
        return base,extra

    def test_equal_initial_predictions_and_frozen_backbone_after_training(self):
        base,extra=self.model_fixture()
        rng=np.random.default_rng(5); w=rng.normal(0,1,(4,3,17,13,4)).astype(np.float32)
        times=np.array(['2024061400','2024061401','2024061402','2024061403'])
        stats=dict(mu_x=torch.zeros(4),sd_x=torch.ones(4),CLIM=torch.zeros(24,3,3,4),ASD=torch.ones(4))
        before=t1.predict(extra,w,times,stats,'cpu',4)
        np.testing.assert_array_equal(before,t1.predict(base,w,times,stats,'cpu',4))
        frozen={n:p.detach().clone() for n,p in extra.named_parameters() if not p.requires_grad}
        target=before.copy(); target[...,2:4]+=2
        cfg=json.loads(json.dumps(t1.DEFAULTS)); cfg.update(epochs=1,learning_rate=0.001,batch_size=2)
        t1.fit_wind_head(extra,w,target,times,stats,0,cfg,'cpu')
        after=t1.predict(extra,w,times,stats,'cpu',4)
        np.testing.assert_array_equal(before[...,:2],after[...,:2])
        self.assertFalse(np.array_equal(before[...,2:4],after[...,2:4]))
        self.assertGreater(torch.count_nonzero(extra.dec_wind[0].weight[:,73:]).item(),0)
        for n,p in extra.named_parameters():
            if n in frozen:self.assertTrue(torch.equal(p,frozen[n]))

    def test_parameter_increment_is_only_702(self):
        base,extra=self.model_fixture()
        self.assertEqual(sum(p.numel() for p in extra.parameters())-sum(p.numel() for p in base.parameters()),702)
        self.assertEqual(sum(p.numel() for p in extra.parameters() if p.requires_grad),40172)

    def test_gate_requires_improvement_over_both_controls(self):
        times=np.array(['2024061600','2024061603','2024062400','2024062403'])
        truth=np.zeros((4,2,2,4));truth[...,:2]=[50,280]
        truth[...,2]=[[2,2],[10,10]];truth[...,3]=truth[...,2]*0.5
        baseline=truth.copy();baseline[...,:2]+=[1,0.1];baseline[...,2:4]*=0.7
        control=baseline.copy();control[...,2:4]=truth[...,2:4]*0.8
        candidate=baseline.copy();candidate[...,2:4]=truth[...,2:4]*0.95
        clim=np.zeros(truth.shape)
        cfg=json.loads(json.dumps(t1.DEFAULTS));cfg.update(min_times=1,min_extreme_points=1)
        yes,_=t1.compare_predictions(baseline,control,candidate,truth,times,clim,6.,cfg)
        self.assertTrue(yes['accepted'])
        no,_=t1.compare_predictions(baseline,candidate,candidate,truth,times,clim,6.,cfg)
        self.assertFalse(no['accepted'])
        candidate[0,0,0,1]+=1
        with self.assertRaises(ValueError):t1.compare_predictions(baseline,control,candidate,truth,times,clim,6.,cfg)

    def test_end_to_end_rejection_preserves_every_source_and_reuses_new_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            data,artifacts,cfg=synthetic_artifacts(Path(td))
            original={str(p):t1.sha256(p) for p in artifacts.rglob('*') if p.is_file()}
            result=t1.run_experiment(artifacts,data,cfg)
            self.assertFalse(result['summary']['accepted'])
            self.assertIsNone(result['summary']['exported_submission'])
            self.assertEqual(len(result['summary']['training_records']),6)
            self.assertFalse((result['output_dir']/'submission_T1_candidato.csv').exists())
            for path,digest in original.items():self.assertEqual(t1.sha256(path),digest)
            repeated=t1.run_experiment(artifacts,data,cfg)
            self.assertEqual(result['output_dir'],repeated['output_dir'])
            self.assertTrue(all(r['origin']=='reused' for r in repeated['summary']['training_records']))

    def test_approved_path_exports_candidate_without_touching_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            data,artifacts,cfg=synthetic_artifacts(Path(td))
            digest=t1.sha256(artifacts/'submission.csv')
            # Exercise the final-training/export branch; this is not an empirical acceptance claim.
            real_compare=t1.compare_predictions
            def approved(*args,**kwargs):
                report,blocks=real_compare(*args,**kwargs);report['accepted']=True;report['failed_checks']=[]
                return report,blocks
            with patch.object(t1,'compare_predictions',side_effect=approved):
                result=t1.run_experiment(artifacts,data,cfg)
            self.assertEqual(result['summary']['submission_status'],'candidate_exported_baseline_preserved')
            self.assertEqual(len(result['summary']['training_records']),9)
            self.assertEqual(t1.sha256(artifacts/'submission.csv'),digest)
            output=pd.read_csv(result['summary']['exported_submission']['path'])
            base=pd.read_csv(artifacts/'submission.csv')
            pd.testing.assert_frame_equal(output[['id','RH','T']],base[['id','RH','T']])

    def test_hash_mismatch_stops_before_training(self):
        with tempfile.TemporaryDirectory() as td:
            data,artifacts,cfg=synthetic_artifacts(Path(td))
            with (data/'sample_submission.csv').open('a') as stream:stream.write('\n')
            with self.assertRaisesRegex(ValueError,'hashes'):
                t1.run_experiment(artifacts,data,cfg)
            self.assertFalse((artifacts/'experimentos_T1').exists())

    def test_standalone_notebook_has_live_source_hash_and_runs_real_torch_definitions(self):
        notebook=json.loads((ROOT/'train/terrain_T1.ipynb').read_text(encoding='utf-8'))
        ns={'__name__':'standalone_T1'}
        exec(''.join(notebook['cells'][1]['source']),ns)
        self.assertEqual(ns['T1_CODE_SHA256'],hashlib.sha256(ns['T1_IMPLEMENTATION'].encode()).hexdigest())
        self.assertEqual(ns['T1_IMPLEMENTATION'],t1.implementation_source())
        self.assertEqual(ns['PROTOCOL'],t1.PROTOCOL)
        for c in notebook['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),'standalone','exec')
        # Notebook outputs/Colab metadata may change without requiring regeneration.
        with tempfile.TemporaryDirectory() as td:
            regenerated=json.loads(t1.build_notebook(Path(td)/'new.ipynb').read_text(encoding='utf-8'))
            self.assertEqual([c['source'] for c in notebook['cells']], [c['source'] for c in regenerated['cells']])


if __name__=='__main__':unittest.main()
