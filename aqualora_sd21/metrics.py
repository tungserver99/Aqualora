"""Deterministic per-image AquaLoRA scoring and analytical FPR thresholds."""

from __future__ import annotations

from math import comb
from typing import Iterable, Sequence


def binomial_tail(n: int, threshold: int) -> float:
    """Return P[X >= threshold] for X~Binomial(n, 0.5)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if threshold <= 0:
        return 1.0
    if threshold > n:
        return 0.0
    return sum(comb(n, k) for k in range(threshold, n + 1)) / (2**n)


def threshold_for_fpr(n: int, target_fpr: float) -> tuple[int, float]:
    """Smallest integer t where P[X >= t] <= target_fpr, plus actual tail."""
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be between 0 and 1")
    for threshold in range(n + 1):
        tail = binomial_tail(n, threshold)
        if tail <= target_fpr:
            return threshold, tail
    return n + 1, 0.0


def score_counts(correct_bits: Iterable[int], n_bits: int = 48,
                 targets: Sequence[float] = (1e-6, 0.01)) -> dict:
    """Score raw K_i once; return BA and image-level TPR at fixed thresholds."""
    counts = [int(k) for k in correct_bits]
    if not counts:
        raise ValueError("at least one image score is required")
    if any(k < 0 or k > n_bits for k in counts):
        raise ValueError("correct bit count outside [0, n_bits]")
    result = {"n": len(counts), "mean_bit_accuracy": sum(counts) / (len(counts) * n_bits)}
    for target in targets:
        threshold, nominal = threshold_for_fpr(n_bits, target)
        label = "native" if target == 1e-6 else f"{target:g}"
        result[f"threshold_{label}"] = threshold
        result[f"nominal_fpr_{label}"] = nominal
        result[f"tpr_{label}"] = sum(k >= threshold for k in counts) / len(counts)
    return result


def empirical_fpr(correct_bits: Iterable[int], n_bits: int, threshold: int) -> dict:
    counts = [int(k) for k in correct_bits]
    if not counts:
        raise ValueError("at least one null image score is required")
    fp = sum(k >= threshold for k in counts)
    return {"false_positives": fp, "n_null": len(counts), "empirical_fpr": fp / len(counts)}
