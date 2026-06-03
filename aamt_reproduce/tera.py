"""
WP-01 · TERA projection & VortexGate routing — the PROVABLE core.

Everything in this module is deterministic mathematics. The functions are the
proof: run them and inspect the residuals. This mirrors the in-browser
"Reproduce" panel on the TERA / VortexGate tabs of the visualizer.

NOTE ON IP: the closed-form TERA→Meji projection below is published math
(it appears verbatim in the public demo). The *production* expert-affinity
matrix M₁₆ₓ₉ is patent-pending and is NOT distributed here — `example_affinity`
returns a clearly-labeled illustrative matrix so the routing experiment in
notebook 01 is runnable end-to-end without revealing production specifics.
"""

from __future__ import annotations
import numpy as np


# ── The 16-point Bernoulli product distribution over hypercube vertices ──────
def vp(T: float, E: float, R: float, A: float) -> np.ndarray:
    """p(M_k) for k=0..15. Each dim contributes v if its bit is 1 else (1-v)."""
    out = np.empty(16)
    for k in range(16):
        bT, bE, bR, bA = (k >> 3) & 1, (k >> 2) & 1, (k >> 1) & 1, k & 1
        out[k] = (T if bT else 1 - T) * (E if bE else 1 - E) * \
                 (R if bR else 1 - R) * (A if bA else 1 - A)
    return out


def recover(dist: np.ndarray) -> np.ndarray:
    """Lossless recovery operator: reconstruct (T,E,R,A) from p(M_k).

    Because p is a Bernoulli product, the marginal of bit-d equals dimension d,
    so this returns the original vector up to floating-point epsilon.
    """
    bitsT = np.array([(k >> 3) & 1 for k in range(16)])
    bitsE = np.array([(k >> 2) & 1 for k in range(16)])
    bitsR = np.array([(k >> 1) & 1 for k in range(16)])
    bitsA = np.array([k & 1 for k in range(16)])
    return np.array([dist @ bitsT, dist @ bitsE, dist @ bitsR, dist @ bitsA])


def classify_shell(T, E, R, A) -> str:
    beta = T * E * R * A
    ri = vp(T, E, R, A).max()
    if beta < 0.2:
        return "red"
    if beta < 0.4 and ri < 0.35:
        return "orange"
    if beta < 0.7:
        return "yellow"
    return "green"


# ── Parameter accounting (deterministic) ─────────────────────────────────────
def gate_param_counts(D: int = 2048, n_experts: int = 9) -> dict:
    """VortexGate projects h∈R^D → TERA(4) (+bias); a learned softmax gate maps
    h → n_experts logits (+bias). Closed-form counting, no training involved."""
    vortexgate = 4 * D + 4
    softmax_gate = n_experts * D + n_experts
    return {
        "vortexgate": vortexgate,
        "softmax_gate": softmax_gate,
        "ratio": softmax_gate / vortexgate,
    }


# ── PROVEN checks (return measured residuals) ────────────────────────────────
def check_normalization(n: int = 20000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.02, 0.98, size=(n, 4))
    res = max(abs(vp(*row).sum() - 1.0) for row in v)
    return res  # expect ~1e-16


def check_recovery(n: int = 20000, seed: int = 1) -> float:
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.02, 0.98, size=(n, 4))
    err = 0.0
    for row in v:
        err = max(err, float(np.abs(recover(vp(*row)) - row).max()))
    return err  # expect ~1e-16


# ── ILLUSTRATIVE affinity matrix (NOT the production / patented matrix) ──────
def example_affinity(seed: int = 7) -> np.ndarray:
    """A clearly-labeled, randomly-seeded 16×9 row-stochastic matrix so the
    routing experiment is runnable. Swap in your own M to reproduce production
    routing numbers."""
    rng = np.random.default_rng(seed)
    M = rng.random((16, 9))
    return M / M.sum(axis=1, keepdims=True)


def expert_weights(dist: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Collapse the 16-Meji distribution onto experts: w = Mᵀ p.

    If M is row-stochastic, w sums to 1 (probability mass is preserved)."""
    return M.T @ dist


if __name__ == "__main__":
    print("WP-01 proven checks")
    print(f"  max |Σp − 1|        = {check_normalization():.2e}")
    print(f"  max recovery error  = {check_recovery():.2e}")
    print(f"  param counts        = {gate_param_counts()}")
