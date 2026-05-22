"""Tensor-shape sanity tests. Requires torch + scikit-image to be installed."""

from __future__ import annotations

import os
import sys
import unittest


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


try:
    import torch
    import torch.nn.functional as F   # noqa: F401
except ImportError:                    # pragma: no cover
    torch = None                       # type: ignore[assignment]


@unittest.skipIf(torch is None, "torch not installed")
class TestModelShapes(unittest.TestCase):

    def test_lenet_forward(self) -> None:
        from dpfl.models import LeNet
        m = LeNet(num_classes=10)
        x = torch.randn(7, 1, 28, 28)
        y = m(x)
        self.assertEqual(tuple(y.shape), (7, 10))


@unittest.skipIf(torch is None, "torch not installed")
class TestClippingAndMechanisms(unittest.TestCase):

    def test_l2_clip_within_bound(self) -> None:
        from dpfl.privacy.clipping import clip_l2, l2_norm
        x = torch.randn(1000) * 10
        y = clip_l2(x, max_norm=1.5)
        self.assertLessEqual(float(l2_norm(y)), 1.5 + 1e-5)

    def test_l1_clip_within_bound(self) -> None:
        from dpfl.privacy.clipping import clip_l1, l1_norm
        x = torch.randn(1000) * 10
        y = clip_l1(x, max_norm=2.0)
        self.assertLessEqual(float(l1_norm(y)), 2.0 + 1e-5)

    def test_gaussian_mechanism_shapes(self) -> None:
        from dpfl.privacy.mechanisms import gaussian_mechanism
        x = torch.randn(500)
        y, info = gaussian_mechanism(x, epsilon_round=1.0,
                                     delta_round=1e-5, clip_norm=1.0)
        self.assertEqual(y.shape, x.shape)
        self.assertGreater(info.noise_scale, 0.0)

    def test_laplace_mechanism_shapes(self) -> None:
        from dpfl.privacy.mechanisms import laplace_mechanism
        x = torch.randn(500)
        y, info = laplace_mechanism(x, epsilon_round=1.0, clip_norm=1.0)
        self.assertEqual(y.shape, x.shape)
        self.assertGreater(info.noise_scale, 0.0)


@unittest.skipIf(torch is None, "torch not installed")
class TestFedAvg(unittest.TestCase):

    def test_one_round_runs(self) -> None:
        """Smoke test: one FedAvg round with a tiny synthetic dataset."""
        import numpy as np
        from torch.utils.data import DataLoader, TensorDataset

        from dpfl.fl import (
            Client,
            LocalUpdateConfig,
            Server,
            run_round,
        )
        from dpfl.models import LeNet

        torch.manual_seed(0)
        device = torch.device("cpu")

        # Synthetic MNIST-shaped data
        xs = torch.randn(40, 1, 28, 28)
        ys = torch.randint(0, 10, (40,))
        ds = TensorDataset(xs, ys)

        clients = []
        cfg = LocalUpdateConfig(epochs=1, batch_size=8, lr=0.05)
        for cid in range(4):
            sub = torch.utils.data.Subset(ds, list(range(cid * 10, cid * 10 + 10)))
            clients.append(Client(cid, DataLoader(sub, batch_size=8, shuffle=True), cfg))

        model = LeNet()
        server = Server(model, server_lr=1.0, device=device)
        rng = np.random.default_rng(0)
        stats = run_round(
            server=server, clients=clients, clients_per_round=2,
            rng=rng, device=device,
            dp_mechanism="gaussian", clip_norm=1.0,
            epsilon_round=1.0, delta_round=1e-5,
        )
        self.assertIn("avg_local_loss", stats)
        self.assertGreater(stats["noise_scale"], 0.0)


@unittest.skipIf(torch is None, "torch not installed")
class TestGRNNGeneratorShapes(unittest.TestCase):

    def test_generator_output_shapes(self) -> None:
        from dpfl.attacks.grnn import GRNNGenerator
        g = GRNNGenerator(latent_dim=64, num_classes=10)
        z_x = torch.randn(1, 64)
        z_y = torch.randn(1, 64)
        img, soft = g(z_x, z_y)
        self.assertEqual(tuple(img.shape), (1, 1, 28, 28))
        self.assertEqual(tuple(soft.shape), (1, 10))
        # Image in [0, 1]
        self.assertGreaterEqual(float(img.min()), 0.0)
        self.assertLessEqual(float(img.max()), 1.0)
        # Soft label is a probability distribution
        self.assertAlmostEqual(float(soft.sum().item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
