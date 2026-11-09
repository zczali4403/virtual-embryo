"""Data-free checks for checkpoint compatibility and scientific invariants.

Run from the repository root: python -m unittest discover -s tests -v
"""
import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/task1'))
from vae.model import HurdleVAE
from flow.model import VelocityField, exact_ot_pair, conditional_path, rollout
from flow.trainer import make_intervals
from torch import nn
import math

torch.set_num_threads(1)


class ScientificInvariants(unittest.TestCase):
    def test_ot_preserves_endpoint_gradients(self):
        x0 = torch.tensor([[0., 0.], [10., 0.]], requires_grad=True)
        x1 = torch.tensor([[12., 3.], [1., 2.]], requires_grad=True)
        paired, permutation, cost = exact_ot_pair(x0, x1)
        self.assertEqual(permutation.tolist(), [1, 0])
        self.assertFalse(cost.requires_grad)
        _, _, velocity = conditional_path(x0, paired, torch.full((2, 1), .5), 0., 2.)
        velocity.square().sum().backward()
        torch.testing.assert_close(x0.grad, torch.tensor([[-.5, -1.], [-1., -1.5]]))
        torch.testing.assert_close(x1.grad, torch.tensor([[1., 1.5], [.5, 1.]]))

    def test_joint_fm_updates_encoder_and_anchor_is_fixed(self):
        from train_joint import flow_objective
        torch.manual_seed(7)
        vae = HurdleVAE(genes=16, batches=2, latent=4, hidden=16, dropout=0.).eval()
        field = VelocityField(4, 16, 2)
        x0, x1 = torch.rand(5, 16), torch.rand(5, 16)
        b0 = b1 = torch.zeros(5, dtype=torch.long)
        anchor0, _ = vae.encode(x0, b0); anchor1, _ = vae.encode(x1, b1)
        anchor0 = anchor0.detach().requires_grad_(True)
        anchor1 = anchor1.detach().requires_grad_(True)
        args = (vae, field, x0, x1, b0, b1, anchor0, anchor1, torch.zeros(4), 1., 0., 1.,
                torch.full((5, 1), .5))
        fm, anchor_loss, _ = flow_objective(*args)
        self.assertEqual(float(anchor_loss), 0.)
        (fm+.1*anchor_loss).backward()
        self.assertGreater(float(vae.encoder1.linear.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(field.output.weight.grad.abs().sum()), 0.)
        self.assertIsNone(anchor0.grad)
        self.assertIsNone(anchor1.grad)
        vae.zero_grad(); field.zero_grad()
        with torch.no_grad():
            vae.mean.bias.add_(.2)
        _, shifted_anchor, _ = flow_objective(*args)
        self.assertAlmostEqual(float(shifted_anchor), .04, places=6)
        shifted_anchor.backward()
        torch.testing.assert_close(vae.mean.bias.grad, torch.full((4,), .1))

    def test_encoder_fm_ramp_does_not_weaken_flow_training(self):
        from train_joint import flow_objective
        torch.manual_seed(13)
        vae = HurdleVAE(16, 2, 4, 16, dropout=0.).eval()
        field = VelocityField(4, 16, 2)
        x0, x1 = torch.rand(5, 16), torch.rand(5, 16)
        batch = torch.zeros(5, dtype=torch.long)
        with torch.no_grad():
            a0, _ = vae.encode(x0, batch); a1, _ = vae.encode(x1, batch)
        results = []
        for weight in (1., .2, 0.):
            vae.zero_grad(); field.zero_grad()
            fm, _, _ = flow_objective(vae, field, x0, x1, batch, batch, a0, a1,
                torch.zeros(4), 1., 0., 1., torch.full((5, 1), .5), encoder_weight=weight)
            fm.backward()
            results.append((fm.detach(), vae.encoder1.linear.weight.grad.clone(), field.output.weight.grad.clone()))
        for weight, result in zip((1., .2, 0.), results):
            torch.testing.assert_close(result[0], results[0][0], rtol=0, atol=0)
            torch.testing.assert_close(result[1], results[0][1]*weight)
            torch.testing.assert_close(result[2], results[0][2], rtol=0, atol=0)

    def test_ot_respects_dataset_boundaries_unless_pooling_is_requested(self):
        # Disjoint stage coverage distinguishes per-dataset and global adjacency.
        obs = pd.DataFrame([
            ('B', 'E10.5', 2., 'train'),
            ('A', 'E8.5', 0., 'train'),
            ('C', 'E9.5', 1., 'validation'),
            ('B', 'P0', 3., 'train'),
            ('A', 'E10.5', 2., 'validation'),
            ('C', 'E9.5', 1., 'train'),
            ('B', 'E10.5', 2., 'validation'),
            ('A', 'E10.5', 2., 'train'),
            ('A', 'P4', 4., 'train'),
        ], columns=['source', 'stage', 'time', 'split'], index=[f'cell{i}' for i in range(9)])
        parser = importlib.import_module('train_flow').arguments
        config = ['--config', str(ROOT/'configs/task1/flow.json')]
        for args in ([], config, config + ['--pairing', 'pooled']):
            with self.subTest(args=args):
                cfg = parser(args)
                pooled = '--pairing' in args
                self.assertEqual(cfg.pairing, 'pooled' if pooled else 'within_dataset')
                intervals = make_intervals(obs, cfg)
                if pooled:
                    expected_intervals = [('pooled', 'E8.5', 'E9.5'), ('pooled', 'E9.5', 'E10.5'),
                                          ('pooled', 'E10.5', 'P0'), ('pooled', 'P0', 'P4')]
                    weights = [.25, .25, .25, .25]
                else:
                    expected_intervals = [('A', 'E8.5', 'E10.5'), ('A', 'E10.5', 'P4'),
                                          ('B', 'E10.5', 'P0')]
                    weights = [.25, .25, .5]
                self.assertEqual([(bank['source'], bank['stage0'], bank['stage1']) for bank in intervals],
                                 expected_intervals)
                for bank, weight in zip(intervals, weights):
                    self.assertAlmostEqual(bank['weight'], weight)
                    self.assertLess(bank['t0'], bank['t1'])
                    for side in (0, 1):
                        for split in ('train', 'validation'):
                            expected = set(i for i, row in enumerate(obs.itertuples())
                                           if row.stage == bank[f'stage{side}'] and row.split == split
                                           and (pooled or row.source == bank['source']))
                            self.assertEqual(set(bank[f'{split}{side}']), expected)

    def test_hurdle_checkpoint_roundtrip_mask_and_mass(self):
        for objective in ('nll', 'mse'):
            with self.subTest(objective=objective):
                torch.manual_seed(2026)
                model = HurdleVAE(genes=64, batches=2, latent=8, hidden=16, positive_loss=objective).eval()
                model.observed_gene_mask[1, 32:] = False
                buffer = io.BytesIO()
                torch.save(dict(architecture=model.architecture, model=model.state_dict()), buffer)
                buffer.seek(0)
                saved = torch.load(buffer, weights_only=True)
                restored = HurdleVAE(**saved['architecture']).eval()
                restored.load_state_dict(saved['model'], strict=True)
                z = torch.randn(4, 8)
                batch = torch.tensor([0, 1, 0, 1])
                budget = torch.tensor([10000., 6000., 10000., 6000.])
                samples = [m.sample(z, batch, target_sum=budget,
                           generator=torch.Generator().manual_seed(11)) for m in (model, restored)]
                torch.testing.assert_close(samples[0], samples[1], rtol=0, atol=0)
                self.assertTrue(torch.isfinite(samples[1]).all())
                self.assertFalse((samples[1] < 0).any())
                self.assertFalse(samples[1][~restored.observed_gene_mask[batch]].any())
                torch.testing.assert_close(samples[1].expm1().sum(1), budget, rtol=1e-5, atol=1e-3)

    def test_ot_velocity_and_integration(self):
        device = torch.device('cpu')
        import itertools
        torch.manual_seed(2)
        a = torch.randn(5, 3, device=device, dtype=torch.float64)
        b = torch.randn(5, 3, device=device, dtype=torch.float64)
        paired, perm, value = exact_ot_pair(a, b)
        exact = min(float((a-b[list(order)]).square().sum(1).mean()) for order in itertools.permutations(range(5)))
        assert abs(float(value)-exact) < 1e-9
        assert sorted(perm.cpu().tolist()) == list(range(5))
        s = torch.rand((5, 1), device=device, dtype=torch.float64)
        _, _, velocity = conditional_path(a, paired, s, 2., 5.)
        epsilon = 1e-5
        plus = conditional_path(a, paired, s+epsilon/3, 2., 5.)[0]
        minus = conditional_path(a, paired, s-epsilon/3, 2., 5.)[0]
        torch.testing.assert_close((plus-minus)/(2*epsilon), velocity, rtol=1e-8, atol=1e-8)
        field = VelocityField(3, 16, 2).to(device)
        loss = (field(a.float(), s.float())-velocity.float()).square().mean()
        loss.backward()
        assert field.output.weight.grad.abs().sum() > 0
        class LinearField(nn.Module):
            def forward(self, z, t):
                return .2*z
        start = torch.ones(5, 3, device=device)
        end = rollout(LinearField(), start, 0., 2., 12)
        torch.testing.assert_close(end, start*math.exp(.4), rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(rollout(LinearField(), end, 2., 0., 12), start, rtol=2e-5, atol=2e-5)
        print('PASS: exact OT optimum/marginals, time-scaled path velocity, gradients, forward/backward RK4.')


class ExperimentConfiguration(unittest.TestCase):
    def test_joint_flow_defaults_align_with_frozen_baseline(self):
        joint = importlib.import_module('train_joint').arguments(['--config', str(ROOT/'configs/task1/joint.json')])
        frozen = importlib.import_module('train_flow').arguments(['--config', str(ROOT/'configs/task1/flow.json')])
        for j, f in (('steps', 'steps'), ('ot_batch_size', 'batch_size'), ('flow_lr', 'lr'),
                     ('hidden', 'hidden'), ('depth', 'depth'), ('warmup_steps', 'warmup_steps'),
                     ('ema_decay', 'ema_decay'), ('validation_fraction', 'validation_fraction'), ('seed', 'seed')):
            self.assertEqual(getattr(joint, j), getattr(frozen, f))
        self.assertAlmostEqual(joint.vae_lr/joint.flow_lr, .1)
        self.assertNotIn('flow_dir', vars(joint))
        self.assertNotIn('freeze_vae', vars(joint))

    def test_checked_in_configs_match_parser_options(self):
        for entry, name in (('train_vae', 'vae'), ('train_flow', 'flow'), ('train_joint', 'joint'), ('predict', 'predict')):
            with self.subTest(entry=entry):
                parser = importlib.import_module(entry).arguments
                path = ROOT/'configs/task1'/f'{name}.json'
                settings = json.loads(path.read_text())
                defaults = vars(parser([]))
                self.assertTrue(set(settings) <= defaults.keys())
                configured = vars(parser(['--config', str(path)]))
                for key, value in settings.items():
                    self.assertEqual(configured[key], value)

    def test_command_line_overrides_config_and_converts_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'experiment.json'
            path.write_text(json.dumps(dict(threads=3, seed=17, device='cpu', output_dir='runs/configured')))
            for entry in ('train_vae', 'train_flow', 'train_joint', 'predict'):
                with self.subTest(entry=entry):
                    cfg = importlib.import_module(entry).arguments(['--config', str(path), '--threads', '2'])
                    self.assertEqual((cfg.threads, cfg.seed, cfg.device), (2, 17, 'cpu'))
                    self.assertEqual(cfg.output_dir, Path('runs/configured'))

    def test_mse_override_keeps_its_separate_output_default(self):
        parser = importlib.import_module('train_vae').arguments
        cfg = parser(['--config', str(ROOT/'configs/task1/vae.json'), '--positive-loss', 'mse'])
        self.assertEqual(cfg.positive_loss, 'mse')
        self.assertEqual(cfg.output_dir.name, '01.hurdle_mse_vae')


class PortableEntrypoints(unittest.TestCase):
    def test_cli_help_without_local_data_or_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary)
            shutil.copytree(ROOT/'code', checkout/'code', ignore=shutil.ignore_patterns('__pycache__'))
            for entry in ('task1/train_vae.py', 'task1/train_flow.py', 'task1/train_joint.py', 'task1/predict.py',
                          'task1/plot_umap.py'):
                with self.subTest(entry=entry):
                    result = subprocess.run([sys.executable, str(checkout/'code'/entry), '--help'],
                                            cwd=checkout, text=True, capture_output=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('usage:', result.stdout)
            self.assertFalse((checkout/'data').exists())
            self.assertFalse((checkout/'output').exists())


if __name__ == '__main__':
    unittest.main()
