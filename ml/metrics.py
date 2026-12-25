"""评估指标：精确率、召回率、Macro-F1 与混淆矩阵。

方案 5.3 输出口径：列出各类指标、Macro-F1、混淆矩阵与样本数；
默认导出不含原文。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(y_true: list, y_pred: list, labels: list) -> dict:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    p, r, f1, support = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=labels)
    per_class = {}
    for i, label in enumerate(labels):
        per_class[str(label)] = {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
    return {
        "n": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_precision": round(float(p.mean()), 4),
        "macro_recall": round(float(r.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [str(l) for l in labels],
            "rows_are_true": True,
            "matrix": cm.tolist(),
        },
    }


def threshold_sweep(scores: np.ndarray, y_true: list) -> dict:
    """二分类判定阈值选参：在验证集上取 Macro-F1 最高的阈值（F12 单条试算口径）。"""
    yt = np.asarray(y_true)
    best = None
    for t in np.round(np.arange(0.20, 0.81, 0.01), 2):
        pred = (np.asarray(scores) >= t).astype(int)
        tp = int(((pred == 1) & (yt == 1)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())
        tn = int(((pred == 0) & (yt == 0)).sum())
        pos_precision = tp / (tp + fp) if tp + fp else 0.0
        pos_recall = tp / (tp + fn) if tp + fn else 0.0
        neg_precision = tn / (tn + fn) if tn + fn else 0.0
        neg_recall = tn / (tn + fp) if tn + fp else 0.0
        f1_pos = 2 * pos_precision * pos_recall / (pos_precision + pos_recall) if pos_precision + pos_recall else 0.0
        f1_neg = 2 * neg_precision * neg_recall / (neg_precision + neg_recall) if neg_precision + neg_recall else 0.0
        macro_f1 = (f1_pos + f1_neg) / 2
        if best is None or macro_f1 > best["val_macro_f1"]:
            best = {
                "threshold": float(t),
                "val_macro_f1": round(float(macro_f1), 4),
                "val_positive_precision": round(float(pos_precision), 4),
                "val_positive_recall": round(float(pos_recall), 4),
            }
    return best


def confidence_threshold_sweep(
    probs: np.ndarray,
    y_true: list,
    labels: list,
    min_accepted_accuracy: float = 0.85,
) -> dict:
    """为“暂时无法判断”选阈值（4.2 交互规则）。

    规则：在接受样本准确率不低于 min_accepted_accuracy 的前提下，最大化覆盖率，
    即在保证建议标签靠得住的同时尽量多给提示。
    """
    pred_idx = probs.argmax(axis=1)
    max_prob = probs.max(axis=1)
    yt = np.asarray(y_true)
    label_arr = np.asarray(labels)
    correct = label_arr[pred_idx] == yt

    best = None
    for t in np.round(np.arange(0.10, 0.91, 0.01), 2):
        mask = max_prob >= t
        coverage = float(mask.mean())
        if coverage < 0.05:
            continue
        acc = float(correct[mask].mean())
        if acc < min_accepted_accuracy:
            continue
        if best is None or coverage > best["coverage"]:
            best = {
                "threshold": float(t),
                "coverage": round(coverage, 4),
                "accepted_accuracy": round(acc, 4),
            }
    if best is None:
        return {
            "threshold": 1.0,
            "coverage": 0.0,
            "accepted_accuracy": float(correct.mean()),
            "rule": f"未找到满足准确率 {min_accepted_accuracy} 的阈值，改为只输出高置信结果",
        }
    best["rule"] = f"接受准确率 >= {min_accepted_accuracy} 时最大化覆盖率"
    return best
