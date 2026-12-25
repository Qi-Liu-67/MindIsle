"""个人端情绪标签模型：句级 6 类分类 + 置信阈值 + 原文位置。

产出可直接被 FastAPI 加载（方案 6.1「仅加载个人端情绪资源」）：
  models/emotion-6class/v1/model.joblib     向量器 + 分类器 + 阈值
  models/emotion-6class/v1/labels.json      标签与展示名
  models/emotion-6class/v1/metrics.json     验证集/测试集指标与混淆矩阵
  models/emotion-6class/v1/predictions_test.csv  测试预测（不含原文）
  models/emotion-6class/v1/manifest.json    数据版本、超参、口径与环境

用法：
  python -m ml.train_emotion
  python -m ml.train_emotion --version v1 --c-grid 1,2,4
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from .common import (
    EMOTION_DIR,
    EMOTION_DISPLAY,
    EMOTION_LABELS,
    MODEL_DIR,
    clean_text,
    env_versions,
    load_emotion_splits,
    now_iso,
    sha256_of,
    write_json,
)
from .features import TextFeatures, feature_probe
from .metrics import classification_metrics, confidence_threshold_sweep

warnings.filterwarnings("ignore", category=FutureWarning)


def train(version: str, c_grid: list[float]) -> dict:
    t0 = time.time()
    data = load_emotion_splits()
    splits = data["splits"]
    train_rows, eval_rows, test_rows = splits["train"], splits["eval"], splits["test"]
    print(f"[data] train={len(train_rows)} eval={len(eval_rows)} test={len(test_rows)}")
    print(f"[data] 去重去污明细={data['stats']}")

    x_train = [r["text"] for r in train_rows]
    y_train = [r["label"] for r in train_rows]
    x_eval = [r["text"] for r in eval_rows]
    y_eval = [r["label"] for r in eval_rows]
    x_test = [r["text"] for r in test_rows]
    y_test = [r["label"] for r in test_rows]

    # 词表只在训练集拟合（5.1）
    features = TextFeatures(min_df=2, max_df=0.9, max_features=200_000)
    matrix_train = features.fit_transform(x_train)
    matrix_eval = features.transform(x_eval)
    print(f"[feature] 词级={features.word_dim} 字符级={features.char_dim} 非零={matrix_train.nnz}")

    best = None
    trials = []
    for c in c_grid:
        clf = LogisticRegression(
            C=c, solver="lbfgs", max_iter=2000, class_weight="balanced"
        )
        clf.fit(matrix_train, y_train)
        macro_f1 = classification_metrics(
            y_eval, clf.predict(matrix_eval).tolist(), EMOTION_LABELS
        )["macro_f1"]
        trials.append({"C": c, "eval_macro_f1": macro_f1})
        print(f"[select] C={c} eval_macro_f1={macro_f1}")
        if best is None or macro_f1 > best["macro_f1"]:
            best = {"C": c, "macro_f1": macro_f1, "clf": clf}

    clf = best["clf"]

    # “暂时无法判断”阈值：在验证集上按覆盖率与准确率折中选取（4.2）
    eval_probs = clf.predict_proba(matrix_eval)
    threshold_info = confidence_threshold_sweep(eval_probs, y_eval, EMOTION_LABELS)
    threshold = threshold_info["threshold"]
    print(f"[threshold] {threshold_info}")

    eval_pred = clf.predict(matrix_eval).tolist()
    test_probs = clf.predict_proba(matrix_test := features.transform(x_test))
    test_pred = test_probs.argmax(axis=1)
    test_scores = test_probs.max(axis=1)
    test_pred_labels = [EMOTION_LABELS[int(i)] for i in test_pred]

    metrics = {
        "eval": classification_metrics(y_eval, eval_pred, EMOTION_LABELS),
        "test": classification_metrics(y_test, test_pred_labels, EMOTION_LABELS),
        "confidence": threshold_info,
        "selection_trials": trials,
    }
    print(f"[eval] macro_f1={metrics['eval']['macro_f1']} acc={metrics['eval']['accuracy']}")
    print(f"[test] macro_f1={metrics['test']['macro_f1']} acc={metrics['test']['accuracy']}")

    out_dir = MODEL_DIR / "emotion-6class" / version
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "artifact": "emotion-6class",
        "version": version,
        "features": features,
        "clf": clf,
        "labels": EMOTION_LABELS,
        "display": EMOTION_DISPLAY,
        "confidence_threshold": threshold,
        "max_chars": 500,
        "ngram_range": list(features.word.ngram_range),
        "word_dim": features.word_dim,
    }
    joblib.dump(bundle, out_dir / "model.joblib", compress=3)

    write_json(
        out_dir / "labels.json",
        {
            "order": EMOTION_LABELS,
            "display": EMOTION_DISPLAY,
            "source": "data/BERT/usual_*.txt（6 类情绪语料，语料级标签）",
            "note": "展示名仅用于界面；个人端标签可与用户自评不一致，以用户确认为准",
        },
    )
    write_json(out_dir / "metrics.json", metrics)

    with open(out_dir / "predictions_test.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "true_label", "pred_label", "score", "accepted"])
        for row, pred, score in zip(test_rows, test_pred, test_scores):
            writer.writerow(
                [
                    f"E{row['id']:06d}",
                    row["label"],
                    EMOTION_LABELS[int(pred)],
                    round(float(score), 6),
                    int(score >= threshold),
                ]
            )

    manifest = {
        "artifact": "emotion-6class",
        "version": version,
        "created_at": now_iso(),
        "purpose": "个人端 U03 建议标签：句级情绪分类，返回原文起止位置，供点击定位",
        "algorithm": {
            "features": "jieba 词级 1-2 gram + 字符级 2-3 gram 两路 TF-IDF（min_df=2，max_df=0.9，sublinear_tf，L2）",
            "model": "LogisticRegression（multinomial，class_weight=balanced）",
            "selected_C": best["C"],
            "c_grid": c_grid,
            "vocab_size": int(matrix_train.shape[1]),
            "word_vocab": int(features.word_dim),
            "char_vocab": int(features.char_dim),
        },
        "label_definition": {
            "labels": EMOTION_LABELS,
            "display": EMOTION_DISPLAY,
            "granularity": "语料每篇一个标签，训练按篇，推理按句，句子位置由分句结果回标",
        },
        "data": {
            "dataset_version": "dataset-" + now_iso()[:10],
            "sources": [
                {
                    "path": str((EMOTION_DIR / f).relative_to(EMOTION_DIR.parent.parent)),
                    "sha256": sha256_of(EMOTION_DIR / f),
                }
                for f in ("usual_train.txt", "usual_eval_labeled.txt", "usual_test_labeled.txt")
            ],
            "split_stats": data["stats"],
            "dedupe_rule": "集内去重；跨集按 test > eval > train 保留，删除上游重复项",
        },
        "evaluation": {
            "primary_split": "test",
            "macro_f1_test": metrics["test"]["macro_f1"],
            "accuracy_test": metrics["test"]["accuracy"],
            "confidence_threshold": threshold,
            "threshold_coverage": threshold_info["coverage"],
            "threshold_accuracy": threshold_info["accepted_accuracy"],
        },
        "runtime": {
            "confidence_threshold": threshold,
            "max_chars": 500,
            "behavior_below_threshold": "不输出该句标签，界面提示“暂时无法判断”，允许手动记录",
        },
        "probe": feature_probe(
            features.word, clf.coef_[EMOTION_LABELS.index("sad")][: features.word_dim], 12
        ),
        "env": env_versions(),
        "notes": [
            "模型只做语料情绪类别判断，不能当作抑郁诊断依据（5.3 输出口径）",
            "阈值以下的句子不产生建议标签，避免无依据提示",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "manifest.json", manifest)
    print(f"[done] {out_dir} 用时 {time.time() - t0:.1f}s")
    return {"dir": str(out_dir), "metrics": metrics, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="训练个人端 6 类情绪标签模型")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--c-grid", default="2,4,8")
    args = parser.parse_args()
    c_grid = [float(x) for x in args.c_grid.split(",") if x.strip()]
    train(args.version, c_grid)


if __name__ == "__main__":
    main()
