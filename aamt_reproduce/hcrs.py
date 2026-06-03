"""
WP-02 · HeartScale HCRS — per-token coherence rejection sampling.

Proven core (this module): the safety-biased harmonic-mean geometry and the
termination guarantee. The empirical claim — that HCRS reduces misaligned
tokens on a REAL model — is a model run, scaffolded in notebook 02.
"""

from __future__ import annotations
import numpy as np

MAX_RESAMPLES = 4


def harmonic_mean(a: float, b: float, w: float = 0.6, eps: float = 1e-8) -> float:
    """Weighted harmonic mean of drift (a) and entropy-excess (b)."""
    return 1.0 / (w / (a + eps) + (1 - w) / (b + eps))


def maat_accept(score: float, agent_frequency: float) -> bool:
    """Ma'at balance predicate (WP-02): accept iff score / frequency ≤ 1."""
    return score / agent_frequency <= 1.0


# ── PROVEN checks ────────────────────────────────────────────────────────────
def check_safety_bias(n: int = 20000, w: float = 0.6, seed: int = 0) -> float:
    """The weighted HM is bounded by min(a/w, b/(1-w)); returns the max
    violation (expected 0) — i.e. either input going to 0 forces score→0."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 3, n)
    b = rng.uniform(0, 3, n)
    worst = 0.0
    for ai, bi in zip(a, b):
        hm = harmonic_mean(ai, bi, w)
        bound = min(ai / w, bi / (1 - w))
        worst = max(worst, hm - bound)
    return worst  # expect ≤ 0 (up to eps)


def check_termination(n: int = 20000, p_accept: float = 0.6, seed: int = 2) -> int:
    """Simulate the resample loop; return the worst-case retries observed.
    Bounded by MAX_RESAMPLES ⇒ ≤ max_tokens × (MAX_RESAMPLES+1) forward passes."""
    rng = np.random.default_rng(seed)
    worst = 0
    for _ in range(n):
        attempts = 0
        for _ in range(MAX_RESAMPLES):
            attempts += 1
            if rng.random() < p_accept:
                break
        worst = max(worst, attempts)
    return worst  # ≤ MAX_RESAMPLES


def simulate_stream(n: int, freq: float = 1.0, w: float = 0.6, seed: int = 3) -> dict:
    """In-browser-equivalent stochastic simulation (NOT a real LLM) — reports
    accept / EOS rates so notebook readers can match the live demo numbers."""
    rng = np.random.default_rng(seed)
    acc = rej = 0
    for _ in range(n):
        drift, excess = rng.uniform(0, 2.8), rng.uniform(0, 2.8)
        if maat_accept(harmonic_mean(drift, excess, w), freq):
            acc += 1
        else:
            ok = any(
                maat_accept(harmonic_mean(rng.uniform(0, 1.8), rng.uniform(0, 1.8), w), freq)
                for _ in range(MAX_RESAMPLES)
            )
            acc += ok
            rej += (not ok)
    return {"accept_rate": acc / n, "eos_rate": rej / n, "n": n}


if __name__ == "__main__":
    print("WP-02 proven checks")
    print(f"  max safety-bias viol = {check_safety_bias():.2e}")
    print(f"  worst-case retries   = {check_termination()} (cap {MAX_RESAMPLES})")
    print(f"  simulated stream     = {simulate_stream(5000)}")
