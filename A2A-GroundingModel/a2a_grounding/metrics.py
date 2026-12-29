"""Grounding metrics (paper, "Grounding metrics").

For N evaluated mask pairs (pred_n, ref_n) with I_n = |pred_n & ref_n|,
U_n = |pred_n | ref_n| and J_n = I_n / U_n:

    gIoU     = mean_n J_n
    cIoU     = sum_n I_n / sum_n U_n
    P@50     = fraction of pairs with J_n >= 0.5
    P@50-95  = mean over thresholds 0.50:0.05:0.95 of the fraction with J_n >= t

All values are returned as percentages. A pair whose prediction and reference
are both empty (U_n = 0) counts as J_n = 1.
"""

from typing import Dict, Iterable, Tuple

import numpy as np

THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)


def intersection_union(pred: np.ndarray, ref: np.ndarray) -> Tuple[int, int]:
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError(f"mask shapes differ: {pred.shape} vs {ref.shape}")
    return int(np.logical_and(pred, ref).sum()), int(np.logical_or(pred, ref).sum())


def summarize(pairs: Iterable[Tuple[int, int]]) -> Dict[str, float]:
    pairs = list(pairs)
    if not pairs:
        return {"N": 0}
    inter = np.array([p[0] for p in pairs], dtype=np.float64)
    union = np.array([p[1] for p in pairs], dtype=np.float64)
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return {
        "N": len(pairs),
        "gIoU": 100.0 * float(iou.mean()),
        "cIoU": 100.0 * float(inter.sum() / max(union.sum(), 1.0)),
        "P@50": 100.0 * float((iou >= 0.5).mean()),
        "P@50-95": 100.0 * float(np.mean([(iou >= t).mean() for t in THRESHOLDS])),
    }
