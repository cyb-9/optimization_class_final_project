from __future__ import annotations

import unittest

import numpy as np

from src.data import add_gaussian_noise, piecewise_constant_image
from src.models import LogGradientModel, SmoothTVModel
from src.operators import check_adjoint
from src.solvers import gradient_descent_armijo


class CoreTests(unittest.TestCase):
    def test_gradient_adjoint(self):
        self.assertLess(check_adjoint((7, 9), seed=5), 1e-12)

    def test_directional_derivatives(self):
        clean = piecewise_constant_image(8)
        noisy = add_gaussian_noise(clean, 0.05, 11)
        rng = np.random.default_rng(12)
        x = noisy + 0.01 * rng.normal(size=noisy.shape)
        v = rng.normal(size=noisy.shape)
        v /= np.linalg.norm(v)
        models = [
            SmoothTVModel(noisy, lam=0.04, delta=1e-3),
            LogGradientModel(noisy, lam=1e-3, epsilon=0.04),
        ]
        h = 1e-5
        for model in models:
            _, grad = model.value_grad(x)
            fp, _ = model.value_grad(x + h * v)
            fm, _ = model.value_grad(x - h * v)
            finite_difference = (fp - fm) / (2.0 * h)
            self.assertAlmostEqual(finite_difference, float(np.vdot(grad, v)), places=6)

    def test_solver_decreases_objective(self):
        clean = piecewise_constant_image(12)
        noisy = add_gaussian_noise(clean, 0.06, 20)
        model = LogGradientModel(noisy, lam=1e-3, epsilon=0.04)
        initial_value, _ = model.value_grad(noisy)
        result = gradient_descent_armijo(model, noisy, max_iter=100, grad_tol=1e-4)
        self.assertLessEqual(result.objective, initial_value)
        self.assertTrue(np.isfinite(result.grad_inf))


if __name__ == "__main__":
    unittest.main()

