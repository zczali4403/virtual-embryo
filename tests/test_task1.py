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

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/task1'))
from vae.model import HurdleVAE
from flow.model import VelocityField, exact_ot_pair, conditional_path, rollout
from torch import nn
import math

torch.set_num_threads(1)


class ScientificInvariants(unittest.TestCase):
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
    def test_checked_in_configs_match_parser_options(self):
        for entry, name in (('train_vae', 'vae'), ('train_flow', 'flow'), ('predict', 'predict')):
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
            for entry in ('train_vae', 'train_flow', 'predict'):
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
            for entry in ('task1/train_vae.py', 'task1/train_flow.py', 'task1/predict.py',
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
