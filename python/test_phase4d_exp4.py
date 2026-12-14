"""
Unit tests for Phase 4D Experiment 4 utilities:
  - Paired moving-block bootstrap CIs
  - Adaptive transition stability assertions (0 < spectral_radius < 1)
  - Standardized CPU batch-size-1 latency benchmark
"""

from __future__ import annotations

import numpy as np
import torch

from adaptive_ssm import AdaptiveNeuralSSM
from bootstrap_ci import paired_moving_block_bootstrap
from latency_benchmark import standardized_cpu_latency_bs1
from stability_diagnostics import analyze_adaptive_stability


def test_paired_bootstrap_identical_gives_zero() -> None:
    rng = np.random.default_rng(7)
    y_ret = rng.normal(0.0, 1e-4, size=200)
    y_lbl = np.where(y_ret > 5e-6, 2, np.where(y_ret < -5e-6, 0, 1))
    pr = rng.normal(0.0, 1e-4, size=200)
    pl = np.where(pr > 0, 2, 0)

    res = paired_moving_block_bootstrap(y_ret, y_lbl, pr, pl, pr, pl, block_length=16, n_bootstrap=100, seed=42)
    for k in ("delta_dir_acc", "delta_r2", "delta_rmse", "delta_macro_f1"):
        assert abs(res[k]["observed"]) < 1e-12
        assert abs(res[k]["ci95_low"]) < 1e-12
        assert abs(res[k]["ci95_high"]) < 1e-12


def test_paired_bootstrap_detects_improvement() -> None:
    rng = np.random.default_rng(11)
    y_ret = rng.choice([-1e-4, 1e-4], size=200)
    y_lbl = np.where(y_ret > 0, 2, 0)
    pr_good = y_ret * 0.8
    pl_good = y_lbl.copy()
    pr_bad = -y_ret * 0.8
    pl_bad = 2 - y_lbl

    res = paired_moving_block_bootstrap(y_ret, y_lbl, pr_good, pl_good, pr_bad, pl_bad, block_length=20, n_bootstrap=100, seed=42)
    assert res["delta_dir_acc"]["observed"] > 0.9
    assert res["delta_dir_acc"]["ci95_low"] > 0.8


def test_stability_diagnostics_and_invalid_step_counting() -> None:
    torch.manual_seed(42)
    model = AdaptiveNeuralSSM(feature_dim=6, state_dim=16, proj_dim=32)
    X = np.random.default_rng(1).normal(0.0, 1.0, size=(10, 32, 6)).astype(np.float32)
    M = np.ones((10, 32, 6), dtype=bool)
    # Mark 5 timesteps completely invalid across batch item 0
    M[0, :5, :] = False

    diag = analyze_adaptive_stability(model, X, M)
    assert diag["total_timesteps"] == 320
    assert diag["invalid_timesteps"] == 5
    assert diag["valid_timesteps"] == 315
    assert diag["contraction_verified"] is True
    assert 0.0 < diag["spectral_radius_A_t"] < 1.0
    assert diag["spectral_radius_A_t"] == diag["operator_norm_2_A_t"] == diag["max_A_t"]


def test_standardized_latency_bs1() -> None:
    model = AdaptiveNeuralSSM(feature_dim=6, state_dim=16, proj_dim=32)
    lat = standardized_cpu_latency_bs1(model, seq_len=32, warmup_iters=5, timed_iters=20)
    assert lat["num_threads"] == 1
    assert lat["batch_size"] == 1
    assert lat["total_params"] == 2740
    assert lat["median_us"] > 0.0
    assert lat["p99_us"] >= lat["median_us"]


if __name__ == "__main__":
    test_paired_bootstrap_identical_gives_zero()
    test_paired_bootstrap_detects_improvement()
    test_stability_diagnostics_and_invalid_step_counting()
    test_standardized_latency_bs1()
    print("[PASS] All Phase 4D Experiment 4 unit tests passed!")
