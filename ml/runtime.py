"""推理运行时：供后端直接调用的两个入口。

个人端（U02 → U03）：analyze_text 返回建议标签与原文起止位置，默认不写库。
研究端（R03 → R04）：predict_depression 返回类别、分数与贡献词，供单条试算与误判复核。

命令行自检：
  python -m ml.runtime --demo
  python -m ml.runtime --text "今天汇报没发挥好，有些失落。晚上和朋友聊过，轻松多了。"
  python -m ml.runtime --depression "最近什么都提不起兴趣，晚上也睡不着。"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .common import MODEL_DIR, split_sentences
from .features import top_contributions

EMOTION_ARTIFACT = "emotion-6class"
DEPRESSION_ARTIFACT = "depression-binary"


def _artifact_dir(name: str, version: str) -> Path:
    path = MODEL_DIR / name / version
    if not path.exists():
        raise FileNotFoundError(f"模型缺失：{path}，请先运行 python -m ml.train_{'emotion' if name == EMOTION_ARTIFACT else 'depression'}")
    return path


def load_emotion_bundle(version: str = "v1") -> dict:
    return joblib.load(_artifact_dir(EMOTION_ARTIFACT, version) / "model.joblib")


def load_depression_bundle(version: str = "v1", model: str = "logreg") -> dict:
    filename = "lr.joblib" if model in ("logreg", "lr") else "svm.joblib"
    return joblib.load(_artifact_dir(DEPRESSION_ARTIFACT, version) / filename)


# --------------------------------------------------------------------------
# 个人端
# --------------------------------------------------------------------------

def analyze_text(
    text: str,
    bundle: dict | None = None,
    max_chars: int = 500,
    evidence_top_k: int = 4,
) -> dict:
    """分句推理，把句子级情绪回标成原文标签；低置信句子不产出标签。"""
    bundle = bundle or load_emotion_bundle()
    labels_order = bundle["labels"]
    display = bundle["display"]
    threshold = bundle["confidence_threshold"]
    model_meta = {"artifact": bundle["artifact"], "version": bundle["version"]}

    raw = text or ""
    stripped = raw.strip()
    if not stripped:
        return {
            "status": "empty",
            "message": "还没有输入内容，编辑框保持焦点",
            "char_count": len(raw),
            "sentences": [],
            "labels": [],
            "model": model_meta,
        }
    if len(stripped) > max_chars:
        return {
            "status": "too_long",
            "message": f"已超过 {max_chars} 字，建议分段分析；原文不会被截断",
            "char_count": len(stripped),
            "sentences": [],
            "labels": [],
            "model": model_meta,
        }

    sentences = split_sentences(raw)
    if not sentences:
        sentences = [{"start": 0, "end": len(stripped), "text": stripped}]

    segments = [s["text"] for s in sentences]
    matrix = bundle["features"].transform(segments)
    probs = bundle["clf"].predict_proba(matrix)
    pred_idx = probs.argmax(axis=1)
    scores = probs.max(axis=1)

    sentence_out = []
    grouped: dict[str, dict] = {}
    for seg, idx, score in zip(sentences, pred_idx, scores):
        label = labels_order[int(idx)]
        accepted = bool(score >= threshold)
        sentence_out.append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "label": label if accepted else None,
                "display": display[label] if accepted else None,
                "score": round(float(score), 4),
                "accepted": accepted,
            }
        )
        if not accepted:
            continue

        contributions = top_contributions(
            bundle["features"].word,
            bundle["clf"].coef_[int(idx)][: bundle["word_dim"]],
            seg["text"],
            evidence_top_k,
        )
        evidence = [
            {
                "term": c["term"],
                "start": seg["start"] + c["start"],
                "end": seg["start"] + c["end"],
                "contribution": c["contribution"],
            }
            for c in contributions
            if c["start"] >= 0 and c["contribution"] > 0
        ]
        entry = grouped.setdefault(
            label,
            {"label": label, "display": display[label], "score": 0.0, "spans": []},
        )
        entry["score"] = round(max(entry["score"], float(score)), 4)
        entry["spans"].append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "score": round(float(score), 4),
                "evidence": evidence,
            }
        )

    labels = sorted(grouped.values(), key=lambda d: -d["score"])
    status = "ok" if labels else "uncertain"
    message = None if labels else "暂时无法判断，可手动选择感受标签"
    return {
        "status": status,
        "message": message,
        "char_count": len(stripped),
        "sentences": sentence_out,
        "labels": labels,
        "model": model_meta,
        "policy": {
            "confidence_threshold": threshold,
            "writes_to_journal": False,
            "note": "建议标签仅本次展示，用户确认后另行保存",
        },
    }


# --------------------------------------------------------------------------
# 研究端
# --------------------------------------------------------------------------

def predict_depression(
    text: str,
    bundle: dict | None = None,
    model: str = "logreg",
    evidence_top_k: int = 8,
) -> dict:
    """单条试算：返回类别、分数与支持正类的贡献词（含原文位置）。"""
    bundle = bundle or load_depression_bundle(model=model)
    raw = text or ""
    if not raw.strip():
        return {"status": "empty", "message": "空输入，未产生预测"}

    matrix = bundle["features"].transform([raw])
    clf = bundle["clf"]
    if hasattr(clf, "predict_proba"):
        score = float(clf.predict_proba(matrix)[0, 1])
    else:
        margin = float(clf.decision_function(matrix)[0])
        score = float(1.0 / (1.0 + np.exp(-margin)))
    coef = clf.coef_[0][: bundle["word_dim"]]

    label = int(score >= bundle["score_threshold"])
    contributions = top_contributions(bundle["features"].word, coef, raw, evidence_top_k)
    return {
        "status": "ok",
        "model": {
            "artifact": bundle["artifact"],
            "version": bundle["version"],
            "name": bundle.get("model_name", model),
        },
        "label": label,
        "label_display": "存在倾向信号" if label else "未见明显倾向信号",
        "score": round(score, 4),
        "threshold": bundle["score_threshold"],
        "contributions": {
            "support_positive": [c for c in contributions if c["contribution"] > 0],
            "support_negative": [c for c in contributions if c["contribution"] < 0],
        },
        "note": "分数表示模型对语料类别的判断，不用于诊断个人状态（5.3 输出口径）",
    }


# --------------------------------------------------------------------------
# 命令行自检
# --------------------------------------------------------------------------

def _print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="MindIsle 模型推理自检")
    parser.add_argument("--text", help="个人端分析文本")
    parser.add_argument("--depression", help="研究端单条试算文本")
    parser.add_argument("--model", default="logreg", choices=["logreg", "linsvm"])
    parser.add_argument("--demo", action="store_true", help="用方案 4.1 的示例文本自检")
    args = parser.parse_args()

    if args.demo:
        sample = "今天汇报没发挥好，有些失落。晚上和朋友聊过，轻松多了。"
        _print(analyze_text(sample))
        _print(predict_depression("最近什么都提不起兴趣，晚上也睡不着，觉得自己很没用。", model=args.model))
        return
    if args.text:
        _print(analyze_text(args.text))
    if args.depression:
        _print(predict_depression(args.depression, model=args.model))
    if not (args.text or args.depression):
        parser.print_help()


if __name__ == "__main__":
    main()
