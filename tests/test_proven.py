"""Proven-tier checks as pytest assertions. These mirror the visualizer's
in-browser 'VERIFIED LIVE' panels — they should pass on any machine."""

from aamt_reproduce import tera, drrope, hcrs


def test_tera_normalization():
    assert tera.check_normalization() < 1e-9


def test_tera_recovery():
    assert tera.check_recovery() < 1e-9


def test_tera_param_counts():
    c = tera.gate_param_counts()
    assert c["vortexgate"] == 8196 and c["softmax_gate"] == 18441


def test_expert_weights_preserve_simplex():
    import numpy as np
    M = tera.example_affinity()
    w = tera.expert_weights(tera.vp(0.72, 0.65, 0.81, 0.44), M)
    assert abs(w.sum() - 1.0) < 1e-9


def test_drrope_period6():
    assert drrope.check_period6()


def test_drrope_tesla():
    assert drrope.check_tesla_invariant()


def test_hcrs_safety_bias():
    # eps in the harmonic mean admits a ~1e-8 slack; well under 1e-6
    assert hcrs.check_safety_bias() < 1e-6


def test_hcrs_termination():
    assert hcrs.check_termination() <= hcrs.MAX_RESAMPLES
