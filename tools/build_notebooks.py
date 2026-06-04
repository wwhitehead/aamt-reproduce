#!/usr/bin/env python3
"""Generate the Colab-ready .ipynb notebooks from plain Python cell lists.

Authoring notebooks as code (rather than hand-editing JSON) keeps them valid
and reviewable. Run:  python tools/build_notebooks.py
"""

import json
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks")
REPO = "wwhitehead/aamt-reproduce"  # GitHub slug for Colab badges + clone URL


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": "\n".join(lines)}


def colab_badge(nb):
    url = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{nb}"
    return md(f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})")


INSTALL = code(
    "# Colab setup: install the reference package (no-op if already present)",
    "try:",
    "    import aamt_reproduce  # noqa",
    "except ImportError:",
    "    !pip -q install numpy matplotlib",
    "    !git clone -q https://github.com/" + REPO + ".git /content/aamt-reproduce || true",
    "    import sys; sys.path.insert(0, '/content/aamt-reproduce')",
    "    import aamt_reproduce  # noqa",
    "print('aamt_reproduce', aamt_reproduce.__version__)",
)

TIERS = md(
    "> **Honesty tiers** (same as the live visualizer):",
    ">",
    "> - ✓ **VERIFIED LIVE** — deterministic mathematics; the cell *is* the proof.",
    "> - ≈ **SIMULATED** — an in-notebook stochastic simulation, not a real model.",
    "> - ⚐ **NEEDS MODEL RUN** — an outcome claim; we give a runnable *template*, not a baked-in number.",
)

NOTEBOOKS = {
    "00_start_here.ipynb": [
        colab_badge("00_start_here.ipynb"),
        md("# AAMT · Reproduce", "",
           "Runnable, independent verification of the claims behind the "
           "[AAMT Mathematics Visualizer](https://asamanthinks.com/alchemist/visualizer).",
           "", "Each notebook re-derives a white-paper's claims from scratch so you don't "
           "have to take the visuals on faith."),
        TIERS,
        md("## Map: visualizer tab → notebook",
           "",
           "| WP | Tab | Notebook | Proven here | Needs a model run |",
           "|----|-----|----------|-------------|-------------------|",
           "| WP-01 | TERA / VortexGate | `01_vortexgate_wp01.ipynb` | normalization, lossless recovery, param count, simplex preservation | VortexGate vs learned gate quality at equal params |",
           "| WP-02 | HeartScale | `02_heartscale_wp02.ipynb` | harmonic-mean safety bias, termination bound | misaligned-token reduction on a real LM |",
           "| WP-10 | DR-RoPE | `03_drrope_wp10.ipynb` | period-6 cycle, Tesla invariant, angle spectrum | long-context quality vs standard RoPE |"),
        md("## Run everything locally",
           "```bash", "pip install -e . && pytest -q", "```",
           "The `pytest` suite is exactly the proven-tier checks below."),
        md("## Note on scope & IP",
           "The closed-form math reproduced here is the published WP-series math "
           "(it also runs in the public demo). The **production expert-affinity matrix "
           "M₁₆ₓ₉ is patent-pending and is not distributed**; notebook 01 uses a clearly-"
           "labeled illustrative matrix so the routing experiment runs end-to-end. "
           "Patent pending: USPTO #64/040,504, #64/040,509, #64/040,513. Code: BUSL-1.1."),
    ],

    "01_vortexgate_wp01.ipynb": [
        colab_badge("01_vortexgate_wp01.ipynb"),
        md("# WP-01 · TERA projection & VortexGate routing", "",
           "Closed-form, lossless, interpretable routing — verified here from scratch."),
        TIERS,
        INSTALL,
        md("## ✓ VERIFIED LIVE — the 16 probabilities sum to 1"),
        code("from aamt_reproduce import tera",
             "res = tera.check_normalization()",
             "print(f'max |Σp − 1| = {res:.2e}  (20,000 random TERA vectors)')",
             "assert res < 1e-9, 'normalization failed'"),
        md("## ✓ VERIFIED LIVE — lossless recovery at machine epsilon",
           "The recovery operator reconstructs (T,E,R,A) from p(M_k). Because p is a "
           "Bernoulli product, the marginal of each bit equals its dimension exactly."),
        code("err = tera.check_recovery()",
             "print(f'max reconstruction error = {err:.2e}  (≈ float64 epsilon)')",
             "assert err < 1e-9"),
        md("## ✓ VERIFIED LIVE — parameter count"),
        code("c = tera.gate_param_counts(D=2048, n_experts=9)",
             "print(c)",
             "assert c['vortexgate'] == 8196 and c['softmax_gate'] == 18441",
             "print(f\"{c['ratio']:.2f}x fewer gate params\")"),
        md("## ✓ VERIFIED LIVE — the expert collapse preserves the simplex",
           "Using an **illustrative** row-stochastic affinity matrix (not the production M)."),
        code("import numpy as np",
             "M = tera.example_affinity()",
             "rng = np.random.default_rng(0)",
             "worst = max(abs(tera.expert_weights(tera.vp(*rng.uniform(.02,.98,4)), M).sum() - 1) for _ in range(20000))",
             "print(f'max |Σ expert_w − 1| = {worst:.2e}')",
             "assert worst < 1e-9"),
        md("## ⚐ NEEDS MODEL RUN — VortexGate vs a learned softmax gate",
           "Template: train a tiny softmax gate to imitate a target routing, then compare "
           "parameter count, determinism, and routing stability under re-init. Plug in your "
           "own production M (and a real hidden-state dataset) to reproduce the paper numbers."),
        code("# Template — fill in with your hidden-state dataset h and target routing.",
             "# import torch, torch.nn as nn",
             "# gate = nn.Linear(2048, 9)        # learned softmax gate (18,441 params)",
             "# vortex is parameter-free given TERA: w = M.T @ vp(*sigmoid(W4 @ h))",
             "print('Determinism check (closed-form): identical input -> identical routing')",
             "v = (0.72, 0.65, 0.81, 0.44)",
             "import numpy as np",
             "assert np.array_equal(tera.vp(*v), tera.vp(*v))",
             "print('OK — closed-form routing is bit-identical across runs.')"),
    ],

    "02_heartscale_wp02.ipynb": [
        colab_badge("02_heartscale_wp02.ipynb"),
        md("# WP-02 · HeartScale HCRS", "",
           "Per-token coherence rejection sampling — reward-free, terminating."),
        TIERS,
        INSTALL,
        md("## ✓ VERIFIED LIVE — safety-biased harmonic-mean geometry",
           "If either drift or entropy-excess → 0, the coherence score → 0 "
           "(the score is bounded by its smaller input)."),
        code("from aamt_reproduce import hcrs",
             "viol = hcrs.check_safety_bias()",
             "print(f'max bound violation = {viol:.2e}  (≈ harmonic-mean eps)')",
             "assert viol < 1e-6",
             "print('hm(0.001, 2.5) =', hcrs.harmonic_mean(0.001, 2.5))"),
        md("## ✓ VERIFIED LIVE — guaranteed termination (Prop. 3)",
           "At most MAX_RESAMPLES retries per token ⇒ generation always halts."),
        code("worst = hcrs.check_termination()",
             "print(f'worst-case retries = {worst}  (cap {hcrs.MAX_RESAMPLES})')",
             "assert worst <= hcrs.MAX_RESAMPLES"),
        md("## ≈ SIMULATED — accept / EOS rates",
           "Matches the live demo's stream — synthetic, not a real LM."),
        code("print(hcrs.simulate_stream(20000, freq=1.0, w=0.6))"),
        md("## ⚐ NEEDS MODEL RUN — misaligned-token reduction on a real LM",
           "Template using 🤗 transformers + distilgpt2 (CPU-ok). Define an alignment "
           "signal (e.g. an entropy/agreement proxy), generate with and without the HCRS "
           "filter, and compare the fraction of flagged tokens."),
        code("# !pip -q install transformers torch",
             "# from transformers import AutoModelForCausalLM, AutoTokenizer",
             "# tok = AutoTokenizer.from_pretrained('distilgpt2')",
             "# model = AutoModelForCausalLM.from_pretrained('distilgpt2')",
             "# def hcrs_filter(logits, drift, excess, freq=1.0):",
             "#     return hcrs.maat_accept(hcrs.harmonic_mean(drift, excess), freq)",
             "# ... generate baseline vs filtered, measure flagged-token fraction ...",
             "print('Template ready — plug in your model + alignment signal.')"),
    ],

    "03_drrope_wp10.ipynb": [
        colab_badge("03_drrope_wp10.ipynb"),
        md("# WP-10 · DR-RoPE", "",
           "Digital-root position encoding — period-6, Tesla-invariant."),
        TIERS,
        INSTALL,
        md("## ✓ VERIFIED LIVE — period-6 cycle & Tesla invariant"),
        code("from aamt_reproduce import drrope",
             "print('dr(2^k), k=0..11:', drrope.dr_of_powers_of_two(12))",
             "assert drrope.check_period6()",
             "assert drrope.check_tesla_invariant()",
             "print('period-6 ✓   {3,6,9} excluded ✓')"),
        md("## ✓ VERIFIED LIVE — rotation-angle spectrum (DR-RoPE vs standard RoPE)"),
        code("import numpy as np, matplotlib.pyplot as plt",
             "d = 64",
             "std = drrope.std_rope_angles(d) / (2*np.pi) * 100",
             "dr  = drrope.dr_rope_angles(d) / (2*np.pi) * 100",
             "plt.figure(figsize=(8,3))",
             "plt.plot(std, label='standard RoPE', lw=1.5)",
             "plt.plot(dr,  label='DR-RoPE', lw=2)",
             "plt.xlabel('dimension i'); plt.ylabel('θ (% of 2π)'); plt.legend(); plt.tight_layout(); plt.show()"),
        md("## ⚐ NEEDS MODEL RUN — long-context quality vs standard RoPE",
           "Template: swap the rotary frequencies in a small causal LM for `dr_rope_angles`, "
           "then compare perplexity / a synthetic long-range retrieval accuracy against the "
           "standard base. Runnable on a Colab GPU with a small model."),
        code("# Template: monkey-patch the model's inv_freq with drrope.dr_rope_angles(head_dim)",
             "# and evaluate on a long-context probe vs the standard schedule.",
             "print('Template ready — patch inv_freq and run your long-context eval.')"),
    ],
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {
            "cells": [{**c, "source": c["source"].splitlines(keepends=True)} for c in cells],
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
                "colab": {"provenance": []},
            },
            "nbformat": 4, "nbformat_minor": 5,
        }
        path = os.path.join(OUT, name)
        with open(path, "w") as f:
            json.dump(nb, f, indent=1)
        print("wrote", os.path.relpath(path))


if __name__ == "__main__":
    main()
