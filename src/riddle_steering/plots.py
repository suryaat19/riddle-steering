"""Figures. Matplotlib only, no seaborn, no explicit colours."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def plot_layer_curve(curve: np.ndarray, best_layer: int, n_layers: int, early_skip: float,
                     path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, n_layers + 1), curve[1:], marker="o", ms=3)
    ax.axvline(best_layer, ls="--", lw=1, color="black")
    ax.axvspan(0, max(1, int(early_skip * n_layers)), alpha=0.12, color="grey")
    ax.set_xlabel("layer")
    ax.set_ylabel("mean |KL| when patched")
    ax.set_title(f"causal relevance by layer (selected {best_layer}, grey excluded)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vector_reliability(vectors, target: str, behaviors, n_layers: int, best_layer: int,
                            path: str | Path) -> None:
    from .vectors import cosine

    fig, ax = plt.subplots(figsize=(7, 4))
    layers = range(1, n_layers + 1)
    if f"h1_{target}" in vectors:
        ax.plot(layers, [cosine(vectors[f"h1_{target}"][lyr], vectors[f"h2_{target}"][lyr])
                         for lyr in layers], marker="o", ms=3, label=f"split-half {target}")
    for behaviour in behaviors:
        if behaviour == target or f"u_{behaviour}" not in vectors:
            continue
        ax.plot(layers, [cosine(vectors[f"u_{target}"][lyr], vectors[f"u_{behaviour}"][lyr])
                         for lyr in layers], ls=":", lw=1, label=f"vs {behaviour}")
    ax.axvline(best_layer, ls="--", lw=1, color="black")
    ax.axhline(0, lw=0.5, color="grey")
    ax.set_ylim(-1, 1)
    ax.set_xlabel("layer")
    ax.set_ylabel("cosine")
    ax.legend(fontsize=7)
    ax.set_title("vector reliability and behaviour separation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dose_response(dose: pd.DataFrame, target: str, path: str | Path) -> None:
    needed = {"alpha", "delta", "ci_lo", "ci_hi", "lenient_acc_pct", "strict_acc_pct",
              "repetition_rate", "closed_pct", "chain_chars"}
    if not needed.issubset(dose.columns):
        LOGGER.warning("skipping the dose-response figure: missing columns %s",
                       sorted(needed - set(dose.columns)))
        return
    d = dose.dropna(subset=["delta"]).sort_values("alpha")
    if d.empty:
        LOGGER.warning("skipping the dose-response figure: no alpha had enough paired "
                       "observations, so there is nothing to plot")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    lower = (d["delta"] - d["ci_lo"]).clip(lower=0)
    upper = (d["ci_hi"] - d["delta"]).clip(lower=0)
    axes[0].errorbar(d["alpha"], d["delta"], yerr=[lower, upper], marker="o", capsize=3)
    axes[0].axhline(0, lw=0.8, color="grey")
    axes[0].axvline(0, ls="--", lw=1, color="grey")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel(f"change in {target} fraction")
    axes[0].set_title("does the behaviour follow the vector")

    axes[1].plot(d["alpha"], d["lenient_acc_pct"], marker="o", label="lenient")
    axes[1].plot(d["alpha"], d["strict_acc_pct"], marker="s", label="strict")
    axes[1].axvline(0, ls="--", lw=1, color="grey")
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("accuracy %")
    axes[1].legend()
    axes[1].set_title("accuracy guardrail")

    axes[2].plot(d["alpha"], d["repetition_rate"], marker="o", label="repetition rate")
    axes[2].plot(d["alpha"], d["closed_pct"] / 100, marker="s", label="closed fraction")
    axes[2].plot(d["alpha"], d["chain_chars"] / max(d["chain_chars"].max(), 1),
                 marker="^", label="relative length")
    axes[2].axvline(0, ls="--", lw=1, color="grey")
    axes[2].set_xlabel("alpha")
    axes[2].legend(fontsize=8)
    axes[2].set_title("degeneration check")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_self_eval(self_eval: pd.DataFrame, path: str | Path) -> None:
    needed = {"alpha", "tpr_pct", "tnr_pct", "balanced_pct"}
    if not len(self_eval) or not needed.issubset(self_eval.columns):
        LOGGER.warning("skipping the self-evaluation figure: no usable rows")
        return
    d = self_eval.sort_values("alpha")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(d["alpha"], d["tpr_pct"], marker="o", label="TPR")
    ax.plot(d["alpha"], d["tnr_pct"], marker="s", label="TNR")
    ax.plot(d["alpha"], d["balanced_pct"], marker="^", ls="--", label="balanced")
    ax.axvline(0, ls="--", lw=1, color="grey")
    ax.set_xlabel("alpha")
    ax.set_ylabel("%")
    ax.legend()
    ax.set_title("self-evaluation under steering")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
