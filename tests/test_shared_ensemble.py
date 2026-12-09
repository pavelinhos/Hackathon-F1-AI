"""Shared-family mixing and training protocol, using synthetic checkpoints only."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'train'))
import shared_ensemble as se
from test_terrain_t1 import synthetic_artifacts

torch.set_num_threads(1)


def test_config():
    config = json.loads(json.dumps(se.DEFAULTS))
    config.update(shared_epochs={str(s): 1 for s in se.SEEDS}, min_extreme_points=1, min_score_gain=100.)
    return config


class SharedEnsembleTests(unittest.TestCase):
    def model_fixture(self):
        dem = np.arange(9, dtype=np.float32).reshape(3, 3)
        grid = np.zeros((1, 3, 3, 2), dtype=np.float32)
        torch.manual_seed(0)
        return se.SharedNet(grid, dem), dem, grid

    def test_historical_architecture_parameter_budget_and_common_encoder(self):
        model, dem, grid = self.model_fixture()
        torch.manual_seed(0)
        split = se.WindNet(grid, dem, np.zeros((3, 3, 3), dtype=np.float32))
        self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in split.parameters()), 360)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.enc.parameters(), split.enc.parameters())))
        full = se.SharedNet(np.zeros((1, 70, 35, 2)), np.arange(2450, dtype=np.float32).reshape(70, 35))
        self.assertEqual(sum(p.numel() for p in full.parameters()), 143956)
        self.assertEqual(tuple(model(torch.zeros(2, 3, 17, 13, 4), torch.tensor([0., 12.])).shape), (2, 3, 3, 4))
        self.assertEqual(se.DEFAULTS['shared_epochs'], {'0': 21, '1': 23, '2': 22})
        self.assertEqual(se.DEFAULTS['schedule_epochs'], 25)

    def test_blend_uses_raw_physical_values_clips_once_and_does_not_mutate(self):
        a = np.zeros((2, 2, 2, 4)); b = a.copy()
        a[...] = [200, 280, 8, -4]; b[...] = [-20, 284, -2, 6]
        a0, b0 = a.copy(), b.copy()
        raw, mixed = se.mix_predictions(a, b)
        np.testing.assert_array_equal(raw[0, 0, 0], [90, 282, 3, 1])
        np.testing.assert_array_equal(raw, mixed)
        np.testing.assert_array_equal(a, a0); np.testing.assert_array_equal(b, b0)
        self.assertNotEqual(float(mixed[0, 0, 0, 0]), 50.)  # Clipping families first gives 50.
        a[..., 0] = 300; b[..., 0] = 200
        raw, mixed = se.mix_predictions(a, b)
        self.assertTrue((raw[..., 0] == 250).all()); self.assertTrue((mixed[..., 0] == 100).all())
        b[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError): se.mix_predictions(a, b)

    def gate_fixture(self):
        times = np.array(['2024061600', '2024061603', '2024062400', '2024062403'])
        y = np.zeros((4, 2, 2, 4)); y[..., :2] = [50, 280]
        y[..., 2] = [[2, 2], [10, 10]]; y[..., 3] = y[..., 2]*.5
        a, b = y.copy(), y.copy()
        a[..., :2] += [1, .1]; b[..., :2] -= [2, .2]
        a[..., 2:4] *= .6; b[..., 2:4] *= 1.6
        _, mixed = se.mix_predictions(a, b)
        cfg = dict(se.DEFAULTS, min_times=1, min_extreme_points=1)
        return dict(baseline=a, shared=b, mixture=mixed), y, times, np.zeros_like(y), cfg

    def test_worse_individual_can_help_and_both_blocks_must_pass(self):
        predictions, y, times, clim, cfg = self.gate_fixture()
        report, rows = se.compare_predictions(predictions, y, times, clim, 6., cfg)
        gm = {r['model']: r for r in report['global_metrics']}
        self.assertLess(gm['shared']['score'], gm['baseline']['score'])
        self.assertGreater(gm['mixture']['score'], gm['baseline']['score'])
        self.assertTrue(report['accepted']); self.assertEqual(len(rows), 6)
        predictions['mixture'][2:] = predictions['baseline'][2:]
        report, _ = se.compare_predictions(predictions, y, times, clim, 6., cfg)
        self.assertFalse(report['accepted'])
        self.assertTrue(report['block_checks'][0]['passed']); self.assertFalse(report['block_checks'][1]['passed'])

    def test_decomposition_includes_bias_and_matches_direct_mse(self):
        predictions, y, times, _, cfg = self.gate_fixture()
        rows = se.error_diversity(predictions['baseline'], predictions['shared'], y, times, 6., cfg['validation_edges'])
        self.assertEqual(len(rows), 24)
        self.assertLess(float(rows['decomposition_error'].abs().max()), 1e-10)
        self.assertTrue((rows['gain_vs_baseline_mse'] > 0).all())
        rh = rows[(rows.block == 'global') & (rows.variable == 'RH') & (rows.band == 'all')].iloc[0]
        self.assertAlmostEqual(rh.cross_error_mean, -2.)
        self.assertAlmostEqual(rh.mixture_mse_before_RH_clip, .25)
        self.assertTrue(pd.isna(rh.residual_correlation))  # Constant biased errors have no Pearson correlation.

    def test_training_updates_all_parts_and_preserves_schedule_horizon(self):
        model, _, _ = self.model_fixture()
        times = np.array(['2024061400', '2024061401', '2024061402', '2024061403'])
        w = np.random.default_rng(9).normal(size=(4, 3, 17, 13, 4)).astype(np.float32)
        stats = dict(mu_x=torch.zeros(4), sd_x=torch.ones(4), CLIM=torch.zeros(24, 3, 3, 4), ASD=torch.ones(4))
        before = se.predict(model, w, times, stats, 'cpu', 4)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        cfg = test_config()
        scheduler = torch.optim.lr_scheduler.OneCycleLR
        with patch.object(torch.optim.lr_scheduler, 'OneCycleLR', wraps=scheduler) as schedule:
            history = se.fit_shared(model, w, before+1, times, stats, 0, cfg, 'cpu')
        self.assertEqual(schedule.call_args.kwargs['total_steps'], 25)
        self.assertEqual(len(history), 1)
        for key in ['enc.0.weight', 'static', 'dec.0.weight', 'dec.4.weight']:
            self.assertFalse(torch.equal(original[key], model.state_dict()[key]))

    def test_pipeline_reject_resume_training_cutoff_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, _ = synthetic_artifacts(Path(td)); cfg = test_config()
            hashes = {str(p): se.sha256(p) for p in artifacts.rglob('*') if p.is_file()}
            fit = se.fit_shared
            def checked(model, w, y, times, *args):
                self.assertTrue(np.all(times < '2024061600'))
                self.assertEqual(len(times), 48)
                return fit(model, w, y, times, *args)
            with patch.object(se, 'fit_shared', side_effect=checked) as fitted:
                result = se.run_experiment(artifacts, data, cfg)
            self.assertEqual(fitted.call_count, 3)
            self.assertFalse(result['summary']['accepted'])
            self.assertEqual(result['summary']['submission_status'], 'rejected_no_export')
            self.assertEqual(result['summary']['family_weights'], [.5, .5])
            self.assertEqual(len(result['summary']['training_records']), 3)
            self.assertTrue((result['output_dir']/'diversidad_errores.csv').is_file())
            with np.load(result['output_dir']/'ensamble_temporal_mixture_sin_recorte.npz') as mixture:
                self.assertEqual(len(mixture['member_names']), 6)
                np.testing.assert_allclose(mixture['member_weights'], [1/6]*6)
                self.assertEqual(mixture['families'].tolist(), ['split39', 'shared64'])
                with np.load(result['output_dir']/'ensamble_temporal_shared_sin_recorte.npz') as shared:
                    self.assertEqual(len(shared['member_names']), 3)
                    np.testing.assert_allclose(shared['family_weights'], [1.])
                    with np.load(artifacts/'ensamble_temporal_sin_recorte.npz') as baseline:
                        np.testing.assert_array_equal(mixture['pred'], .5*baseline['pred']+.5*shared['pred'])
            self.assertTrue(all(r['origin'] == 'trained_from_scratch' for r in result['summary']['training_records']))
            with patch.object(se, 'fit_shared', side_effect=AssertionError('Should reuse')):
                again = se.run_experiment(artifacts, data, cfg)
            self.assertEqual(result['output_dir'], again['output_dir'])
            self.assertTrue(all(r['origin'] == 'reused' for r in again['summary']['training_records']))
            for path, digest in hashes.items(): self.assertEqual(se.sha256(path), digest)
            self.assertFalse((result['output_dir']/'submission_ensamble_compartido_candidato.csv').exists())

    def test_passing_path_exports_separate_csv_with_aligned_ids(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, _ = synthetic_artifacts(Path(td)); cfg = test_config()
            before = se.sha256(artifacts/'submission.csv')
            compare = se.compare_predictions
            def simulated_pass(*args):
                report, rows = compare(*args); report['accepted'] = True  # Test branching, not a real improvement.
                return report, rows
            with patch.object(se, 'compare_predictions', side_effect=simulated_pass):
                result = se.run_experiment(artifacts, data, cfg)
            self.assertEqual(len(result['summary']['training_records']), 6)
            self.assertEqual(result['summary']['submission_status'], 'candidate_exported_baseline_preserved')
            self.assertEqual(se.sha256(artifacts/'submission.csv'), before)
            candidate = pd.read_csv(result['summary']['exported_submission']['path'])
            sample = pd.read_csv(data/'sample_submission.csv')
            pd.testing.assert_series_equal(candidate.id, sample.id)
            self.assertTrue(candidate.RH.between(0, 100).all())
            self.assertTrue(np.isfinite(candidate[se.VARS].to_numpy()).all())
            self.assertEqual(Path(result['summary']['exported_submission']['path']).name, 'submission_ensamble_compartido_candidato.csv')

    def test_incompatible_cached_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, _ = synthetic_artifacts(Path(td)); cfg = test_config()
            result = se.run_experiment(artifacts, data, cfg)
            checkpoint = result['output_dir']/'modelos/temporal_shared_seed0.pt'
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            payload['signature'] = 'invalid'; torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, 'Checkpoint shared incompatible'):
                se.run_experiment(artifacts, data, cfg)

    def test_hash_mismatch_and_misaligned_predictions_stop_before_training(self):
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, _ = synthetic_artifacts(Path(td)); cfg = test_config()
            path = artifacts/'pred_temporal_seed0.npz'
            with np.load(path) as a: values = {k: a[k] for k in a.files}
            values['times'] = values['times'][::-1]
            np.savez_compressed(path, **values)
            with self.assertRaisesRegex(ValueError, 'Fechas sin ordenar'):
                se.run_experiment(artifacts, data, cfg)
            self.assertFalse((artifacts/'experimentos_ensamble_compartido').exists())
            with (data/'sample_submission.csv').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'hashes'):
                se.run_experiment(artifacts, data, cfg)

    def test_standalone_notebook_runs_without_repo_files_or_dunder_file(self):
        notebook = json.loads((ROOT/'train/shared_ensemble.ipynb').read_text(encoding='utf-8'))
        namespace = {'__name__': 'standalone_shared'}
        exec(''.join(notebook['cells'][1]['source']), namespace)
        self.assertEqual(namespace['SHARED_IMPLEMENTATION'], se.implementation_source())
        self.assertEqual(namespace['SHARED_CODE_SHA256'], hashlib.sha256(se.implementation_source().encode()).hexdigest())
        self.assertNotIn('from terrain_t2 import', namespace['SHARED_IMPLEMENTATION'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code': compile(''.join(cell['source']), 'shared_notebook', 'exec')
        with tempfile.TemporaryDirectory() as td:
            data, artifacts, _ = synthetic_artifacts(Path(td)); cfg = test_config()
            result = namespace['run_experiment'](artifacts, data, cfg, source_sha=namespace['SHARED_CODE_SHA256'])
            self.assertFalse(result['summary']['accepted'])
            self.assertTrue((result['output_dir']/'resultado_ensamble.json').is_file())


if __name__ == '__main__': unittest.main()
