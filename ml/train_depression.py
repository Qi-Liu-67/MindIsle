"""研究端抑郁倾向二分类：同一划分下 TF-IDF + 逻辑回归 / 线性 SVM 对照。

对应方案 F11 训练比较、F12 分类实验、F14 实验归档：
  models/depression-binary/v1/lr.joblib / svm.joblib
  models/depression-binary/v1/metrics.json          验证集选模 + 测试集一次性评估
  models/depression-binary/v1/predictions_test.csv  逐样本分数（不含原文，供 R04 复核）
  models/depression-binary/v1/manifest.json         数据版本、配置、口径与披露

用法：
  python -m ml.train_depression
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from .common import (
    DEPRESSION_DIR,
    MODEL_DIR,
    DEPRESSION_POSITIVE_FROM,
    env_versions,
    load_depression_splits,
    now_iso,
    sha256_of,
    write_json,
)
from .features import TextFeatures, feature_probe
from .metrics import classification_metrics, threshold_sweep

BINARY_LABELS = [0, 1]

warnings.filterwarnings("ignore", category=FutureWarning)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def train(version: str, lr_grid: list[float], svm_grid: list[float], val_ratio: float, seed: int) -> dict:
    t0 = time.time()
    data = load_depression_splits()
    splits = data["splits"]
    train_rows, test_rows = splits["train"], splits["test"]
    print(f"[data] train={len(train_rows)} test={len(test_rows)} notes={data['notes']['level_distribution']}")

    x_all = [r["text"] for r in train_rows]
    y_all = [r["label"] for r in train_rows]
    x_test = [r["text"] for r in test_rows]
    y_test = [r["label"] for r in test_rows]

    # 选模：从训练集切出验证集，词表只在 fit 子集上拟合，测试集始终不参与
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_all, y_all, test_size=val_ratio, random_state=seed, stratify=y_all
    )
    vec_sel = TextFeatures(min_df=2, max_df=0.9, max_features=300_000)
    m_fit = vec_sel.fit_transform(x_fit)
    m_val = vec_sel.transform(x_val)
    print(f"[feature] 选模词级={vec_sel.word_dim} 字符级={vec_sel.char_dim}")

    trials = []
    best_lr, best_svm = None, None
    for c in lr_grid:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=3000, class_weight="balanced")
        clf.fit(m_fit, y_fit)
        val_scores = clf.predict_proba(m_val)[:, 1]
        score = classification_metrics(y_val, clf.predict(m_val).tolist(), BINARY_LABELS)["macro_f1"]
        trials.append({"model": "logreg", "C": c, "val_macro_f1": score})
        print(f"[select] logreg C={c} val_macro_f1={score}")
        if best_lr is None or score > best_lr["score"]:
            best_lr = {"C": c, "score": score, "val_scores": val_scores}
    for c in svm_grid:
        clf = LinearSVC(C=c, loss="squared_hinge", dual=True, class_weight="balanced", max_iter=8000)
        clf.fit(m_fit, y_fit)
        val_scores = _sigmoid(clf.decision_function(m_val))
        score = classification_metrics(y_val, clf.predict(m_val).tolist(), BINARY_LABELS)["macro_f1"]
        trials.append({"model": "linsvm", "C": c, "val_macro_f1": score})
        print(f"[select] linsvm C={c} val_macro_f1={score}")
        if best_svm is None or score > best_svm["score"]:
            best_svm = {"C": c, "score": score, "val_scores": val_scores}

    # 判定阈值同样只在验证集上选，测试集不参与
    lr_threshold = threshold_sweep(best_lr["val_scores"], y_val)
    svm_threshold = threshold_sweep(best_svm["val_scores"], y_val)
    print(f"[threshold] logreg={lr_threshold} linsvm={svm_threshold}")

    # 最终模型：用全部训练数据重拟合词表与参数，测试集只评一次
    features = TextFeatures(min_df=2, max_df=0.9, max_features=300_000)
    m_train = features.fit_transform(x_all)
    m_test = features.transform(x_test)
    print(f"[feature] 最终词级={features.word_dim} 字符级={features.char_dim}")

    lr = LogisticRegression(C=best_lr["C"], solver="lbfgs", max_iter=3000, class_weight="balanced")
    lr.fit(m_train, y_all)
    svm = LinearSVC(C=best_svm["C"], loss="squared_hinge", dual=True, class_weight="balanced", max_iter=8000)
    svm.fit(m_train, y_all)

    lr_prob = lr.predict_proba(m_test)[:, 1]
    svm_score = _sigmoid(svm.decision_function(m_test))
    lr_pred = (lr_prob >= lr_threshold["threshold"]).astype(int)
    svm_pred = (svm_score >= svm_threshold["threshold"]).astype(int)

    metrics = {
        "labels": {"negative": 0, "positive": 1},
        "positive_definition": f"语料原始分级 >= {DEPRESSION_POSITIVE_FROM}",
        "split": {
            "train_fit": len(x_fit),
            "validation": len(x_val),
            "train_full": len(x_all),
            "test": len(x_test),
        },
        "selection": {
            "rule": "validation macro-F1",
            "trials": trials,
            "thresholds": {"logreg": lr_threshold, "linsvm": svm_threshold},
        },
        "models": {
            "logreg": {
                "C": best_lr["C"],
                "val_macro_f1": best_lr["score"],
                "score_threshold": lr_threshold["threshold"],
                "test": classification_metrics(y_test, lr_pred.tolist(), BINARY_LABELS),
            },
            "linsvm": {
                "C": best_svm["C"],
                "val_macro_f1": best_svm["score"],
                "score_threshold": svm_threshold["threshold"],
                "test": classification_metrics(y_test, svm_pred.tolist(), BINARY_LABELS),
            },
        },
        "data_notes": data["notes"],
        "split_stats": data["stats"],
    }
    for name in ("logreg", "linsvm"):
        m = metrics["models"][name]["test"]
        print(f"[test] {name} macro_f1={m['macro_f1']} acc={m['accuracy']} cm={m['confusion_matrix']['matrix']}")

    out_dir = MODEL_DIR / "depression-binary" / version
    out_dir.mkdir(parents=True, exist_ok=True)

    common_bundle = {
        "artifact": "depression-binary",
        "version": version,
        "features": features,
        "labels": BINARY_LABELS,
        "ngram_range": list(features.word.ngram_range),
        "word_dim": features.word_dim,
    }
    joblib.dump(
        {**common_bundle, "model_name": "logreg", "clf": lr, "score_threshold": lr_threshold["threshold"]},
        out_dir / "lr.joblib",
        compress=3,
    )
    joblib.dump(
        {**common_bundle, "model_name": "linsvm", "clf": svm, "score_threshold": svm_threshold["threshold"]},
        out_dir / "svm.joblib",
        compress=3,
    )
    write_json(out_dir / "metrics.json", metrics)

    # 逐样本导出：编号 + 真值 + 预测 + 分数，不含原文（5.3）
    with open(out_dir / "predictions_test.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "true_label", "logreg_pred", "logreg_score", "linsvm_pred", "linsvm_score"])
        for row, lp, lq, sp, sq in zip(test_rows, lr_pred, lr_prob, svm_pred, svm_score):
            writer.writerow([row["id"], row["label"], int(lp), round(float(lq), 6), int(sp), round(float(sq), 6)])

    manifest = {
        "artifact": "depression-binary",
        "version": version,
        "created_at": now_iso(),
        "purpose": "研究端 F11 训练比较 / F12 分类实验：中文短文本抑郁倾向二分类",
        "algorithm": {
            "features": "jieba 词级 1-2 gram + 字符级 2-3 gram 两路 TF-IDF（min_df=2，max_df=0.9，sublinear_tf，L2）",
            "models": {
                "logreg": {"impl": "LogisticRegression", "C": best_lr["C"], "class_weight": "balanced"},
                "linsvm": {"impl": "LinearSVC(squared_hinge)", "C": best_svm["C"], "class_weight": "balanced"},
            },
            "vocab_size": int(m_train.shape[1]),
            "word_vocab": int(features.word_dim),
            "char_vocab": int(features.char_dim),
            "selection": f"train 切 {int(val_ratio * 100)}% 作验证集，按 macro-F1 选参并选判定阈值；测试集仅评一次",
        },
        "label_definition": {
            "positive": f"原始分级 >= {DEPRESSION_POSITIVE_FROM} 记为 1",
            "levels": data["notes"]["level_distribution"],
            "note": "语料分级含义按来源文档为准；本模型只输出倾向二分类，不等价于临床分级",
        },
        "data": {
            "dataset_version": "dataset-" + now_iso()[:10],
            "sources": [
                {
                    "path": str((DEPRESSION_DIR / f).relative_to(DEPRESSION_DIR.parent.parent)),
                    "sha256": sha256_of(DEPRESSION_DIR / f),
                }
                for f in ("DW/train.csv", "DW/test.csv", "MIDDI/train.csv", "MIDDI/test.csv")
            ],
            "split_stats": data["stats"],
            "excluded_columns": data["notes"]["reasoning_excluded"],
            "author_id_available": data["notes"]["author_id_available"],
            "leakage_disclosure": data["notes"]["leakage_disclosure"],
        },
        "evaluation": {
            "primary_split": "test",
            "metrics_file": "metrics.json",
            "predictions_file": "predictions_test.csv",
            "export_without_text": True,
        },
        "probe": {
            "logreg": feature_probe(features.word, lr.coef_[0][: features.word_dim], 12),
            "linsvm": feature_probe(features.word, svm.coef_[0][: features.word_dim], 12),
        },
        "env": env_versions(),
        "notes": [
            "无作者编号，划分按文本去重后沿用来源划分，存在同作者跨集风险，报告中须披露",
            "MIDDI 的 reasoning 列含标签原文，已排除，不得作为特征",
            "分数表示模型对语料类别的判断，不能用于诊断个人状态（5.3）",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "manifest.json", manifest)
    print(f"[done] {out_dir} 用时 {time.time() - t0:.1f}s")
    return {"dir": str(out_dir), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="训练研究端抑郁倾向二分类模型")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--lr-grid", default="1,2,4,8,16")
    parser.add_argument("--svm-grid", default="0.3,1,2,4")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(
        args.version,
        [float(x) for x in args.lr_grid.split(",") if x.strip()],
        [float(x) for x in args.svm_grid.split(",") if x.strip()],
        args.val_ratio,
        args.seed,
    )


if __name__ == "__main__":
    main()
