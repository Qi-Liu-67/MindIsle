"""模型产物读取与推理调用。

研究端展示的数字全部来自 models/ 下的 manifest.json、metrics.json 与
predictions_test.csv，页面不做二次计算，保证界面与产物一致。
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from ml.common import EMOTION_DISPLAY, EMOTION_LABELS, MODEL_DIR

EMOTION = "emotion-6class"
DEPRESSION = "depression-binary"

LABELS = EMOTION_LABELS
DISPLAY = EMOTION_DISPLAY

_emotion_bundle = None
_depression_bundles: dict = {}


def artifact_dir(artifact: str, version: str = "v1") -> Path:
    path = MODEL_DIR / artifact / version
    if not path.exists():
        raise FileNotFoundError(f"缺少模型产物：{path}")
    return path


@lru_cache(maxsize=16)
def _load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def manifest(artifact: str, version: str = "v1") -> dict:
    return _load_json(str(artifact_dir(artifact, version) / "manifest.json"))


def metrics(artifact: str, version: str = "v1") -> dict:
    return _load_json(str(artifact_dir(artifact, version) / "metrics.json"))


@lru_cache(maxsize=4)
def predictions(artifact: str, version: str = "v1") -> tuple[dict, ...]:
    path = artifact_dir(artifact, version) / "predictions_test.csv"
    if not path.exists():
        return ()
    with open(path, encoding="utf-8", newline="") as f:
        return tuple(dict(row) for row in csv.DictReader(f))


@lru_cache(maxsize=1)
def depression_text_map() -> dict:
    """按样本编号回查测试集原文，供研究端误判复核使用（不写入导出文件）。"""
    from ml.common import load_depression_splits

    splits = load_depression_splits()["splits"]["test"]
    return {row["id"]: row["text"] for row in splits}


@lru_cache(maxsize=1)
def emotion_label_stats() -> dict:
    from ml.common import load_emotion_splits

    data = load_emotion_splits()
    stats = {}
    for name, rows in data["splits"].items():
        counts = {label: 0 for label in LABELS}
        for row in rows:
            counts[row["label"]] = counts.get(row["label"], 0) + 1
        stats[name] = counts
    return stats


# --------------------------------------------------------------------------
# 推理（进程内缓存模型，避免每次请求重新反序列化）
# --------------------------------------------------------------------------

def analyze(text: str) -> dict:
    global _emotion_bundle
    from ml.runtime import analyze_text, load_emotion_bundle

    if _emotion_bundle is None:
        _emotion_bundle = load_emotion_bundle()
    return analyze_text(text, bundle=_emotion_bundle, max_chars=500)


def predict(text: str, model: str = "logreg") -> dict:
    from ml.runtime import load_depression_bundle, predict_depression

    key = model if model in ("logreg", "linsvm") else "logreg"
    if key not in _depression_bundles:
        _depression_bundles[key] = load_depression_bundle(model=key)
    return predict_depression(text, bundle=_depression_bundles[key], model=key, evidence_top_k=8)


DEPRESSION_MIN_CHARS = 15


def depression_screen(text: str) -> dict:
    """个人端：把二分类模型压成倾向线索，给出结论、相关表达与倾向分数。

    三档口径与句级标签一致：文本过短时不给结论，避免把一两句话读成状态判定。
    分数是模型对语料类别的概率，不用于诊断个人状态。
    """
    stripped = (text or "").strip()
    if len(stripped) < DEPRESSION_MIN_CHARS:
        return {
            "level": "uncertain",
            "title": "暂时无法判断",
            "summary": "这次文本太短，线索不足。可以把发生了什么、睡眠和食欲的变化多写两句再分析。",
            "terms": [],
            "note": "线索不足时不做倾向结论，也不展示分数。",
        }

    result = predict(stripped, model="logreg")
    score = float(result["score"])
    threshold = float(result["threshold"])
    meta = {"score": round(score, 4), "threshold": threshold, "pct": round(score * 100)}
    if result["label"] != 1:
        return {
            "level": "none",
            "title": "未见明显倾向线索",
            "summary": "这次文本没有出现明显的倾向线索，但这不代表状态一定好：模型读不到你的睡眠、食欲和人际变化。",
            "terms": [],
            "note": "倾向值是模型对语料类别的概率，不等于诊断。",
            **meta,
        }

    terms: list[str] = []
    for item in result.get("contributions", {}).get("support_positive", []):
        term = (item.get("term") or "").strip()
        if not term or term in terms:
            continue
        if not any(ch.isalnum() for ch in term):
            continue
        if not all(ch.isalnum() or ch == " " for ch in term):
            continue
        terms.append(term)
    return {
        "level": "signal",
        "title": "存在倾向线索",
        "summary": "这段文字里有一些与抑郁倾向常见表达相近的线索。它不等于诊断，疲惫、压力或反讽都可能带来类似表达，最终以你的自我判断为准。",
        "terms": terms[:6],
        "note": "倾向值是模型对语料类别的概率，不等于诊断。",
        **meta,
    }


def depression_runtime() -> dict:
    dp = manifest(DEPRESSION)
    m = metrics(DEPRESSION)
    return {
        "artifact": dp["artifact"],
        "version": dp["version"],
        "threshold": m["models"]["logreg"]["score_threshold"],
    }


def emotion_runtime() -> dict:
    em = manifest(EMOTION)
    return {
        "artifact": em["artifact"],
        "version": em["version"],
        "created_at": em["created_at"],
        "max_chars": em["runtime"]["max_chars"],
        "labels": em["label_definition"]["labels"],
        "display": em["label_definition"]["display"],
        "note": em["runtime"]["behavior_below_threshold"],
    }


# --------------------------------------------------------------------------
# 数据集总览（R01）
# --------------------------------------------------------------------------

def _split_rows(stats: dict, names: list[str]) -> list[dict]:
    out = []
    for name in names:
        row = stats.get(name, {})
        out.append(
            {
                "name": {"train": "训练集", "eval": "验证集", "test": "测试集"}.get(name, name),
                "rows_raw": row.get("rows_raw", 0),
                "dup_dropped": row.get("dup_dropped", 0),
                "cross_dropped": row.get("cross_dropped", 0),
                "rows_kept": row.get("rows_kept", 0),
                "positive": row.get("positive"),
                "positive_rate": row.get("positive_rate"),
            }
        )
    return out


def datasets() -> list[dict]:
    em = manifest(EMOTION)
    dp = manifest(DEPRESSION)
    label_stats = emotion_label_stats()

    emotion_rows = []
    for name in ("train", "eval", "test"):
        counts = label_stats.get(name, {})
        total = sum(counts.values()) or 1
        emotion_rows.append(
            {
                "name": {"train": "训练集", "eval": "验证集", "test": "测试集"}[name],
                **{k: em["data"]["split_stats"][name][k] for k in ("rows_raw", "dup_dropped", "cross_dropped", "rows_kept")},
                "dist": [
                    {"display": DISPLAY[label], "label": label, "count": counts.get(label, 0), "pct": round(counts.get(label, 0) * 100 / total)}
                    for label in LABELS
                ],
            }
        )

    label_summary = []
    all_total = sum(
        sum(label_stats.get(name, {}).values()) for name in ("train", "eval", "test")
    ) or 1
    for label in LABELS:
        counts = [label_stats.get(name, {}).get(label, 0) for name in ("train", "eval", "test")]
        label_summary.append(
            {
                "label": label,
                "display": DISPLAY[label],
                "train": counts[0],
                "eval": counts[1],
                "test": counts[2],
                "total": sum(counts),
                "pct": round(sum(counts) * 100 / all_total),
            }
        )

    return [
        {
            "key": "emotion",
            "title": "六类情绪语料",
            "subtitle": "个人端句级建议标签的训练来源",
            "version": em["data"]["dataset_version"],
            "sources": [
                {"path": s["path"], "sha256": s["sha256"][:16], "size": em["data"]["split_stats"][key]["rows_raw"]}
                for s, key in zip(em["data"]["sources"], ("train", "eval", "test"))
            ],
            "splits": emotion_rows,
            "labels": [{"label": label, "display": DISPLAY[label]} for label in LABELS],
            "has_dist": True,
            "label_summary": label_summary,
            "rules": [
                "集内按原文去重，保留首次出现",
                "跨集重复按 test > eval > train 保留，删除上游重复项",
                f"词表只在训练集拟合，验证集与测试集不参与",
            ],
            "notes": em["notes"],
        },
        {
            "key": "depression",
            "title": "抑郁倾向语料",
            "subtitle": "研究端二分类实验的训练来源（DW + MIDDI）",
            "version": dp["data"]["dataset_version"],
            "sources": [
                {
                    "path": s["path"],
                    "sha256": s["sha256"][:16],
                    "size": dp["data"]["split_stats"]["train"]["rows_raw"] if "train" in s["path"] else dp["data"]["split_stats"]["test"]["rows_raw"],
                }
                for s in dp["data"]["sources"]
            ],
            "splits": _split_rows(dp["data"]["split_stats"], ["train", "test"]),
            "labels": [
                {"label": "0", "display": "无倾向信号"},
                {"label": "1", "display": "存在倾向信号"},
            ],
            "has_dist": False,
            "rules": [
                "只用 post_text 作为特征，MIDDI 的 Label/Reasoning 列含标签原文，已剔除",
                "原始分级 0-3，正类定义为 >=1（存在倾向信号）",
                "先集内去重，再按 test 优先删除训练集重复项",
            ],
            "notes": dp["notes"],
            "level_distribution": dp["label_definition"]["levels"],
            "leakage": dp["data"]["leakage_disclosure"],
        },
    ]


# --------------------------------------------------------------------------
# 训练记录（R02）
# --------------------------------------------------------------------------

def run_specs() -> list[dict]:
    em = manifest(EMOTION)
    em_metrics = metrics(EMOTION)
    dp = manifest(DEPRESSION)
    dp_metrics = metrics(DEPRESSION)

    specs = []
    for model_key in ("logreg", "linsvm"):
        model_metrics = dp_metrics["models"][model_key]
        specs.append(
            {
                "artifact": DEPRESSION,
                "version": dp["version"],
                "model": model_key,
                "dataset_version": dp["data"]["dataset_version"],
                "threshold": model_metrics["score_threshold"],
                "created_at": dp["created_at"],
                "metrics": {
                    "test": model_metrics["test"],
                    "validation": dp_metrics["selection"]["thresholds"][model_key],
                    "trials": dp_metrics["selection"]["trials"],
                },
                "config": {
                    "title": "抑郁倾向二分类（研究端）",
                    "features": dp["algorithm"]["features"],
                    "model": dp["algorithm"]["models"][model_key],
                    "selection": dp["algorithm"]["selection"],
                    "label_definition": dp["label_definition"],
                    "vocab": {
                        "total": dp["algorithm"]["vocab_size"],
                        "word": dp["algorithm"]["word_vocab"],
                        "char": dp["algorithm"]["char_vocab"],
                    },
                    "env": dp["env"],
                    "elapsed_seconds": dp["elapsed_seconds"],
                    "probe": dp["probe"][model_key],
                    "notes": dp["notes"],
                    "command": "python -m ml.train_depression --version v1",
                },
            }
        )

    specs.append(
        {
            "artifact": EMOTION,
            "version": em["version"],
            "model": "default",
            "dataset_version": em["data"]["dataset_version"],
            "threshold": em_metrics["confidence"]["threshold"],
            "created_at": em["created_at"],
            "metrics": {
                "test": em_metrics["test"],
                "eval": em_metrics["eval"],
                "confidence": em_metrics["confidence"],
                "trials": em_metrics["selection_trials"],
            },
            "config": {
                "title": "情绪六分类（个人端）",
                "features": em["algorithm"]["features"],
                "model": {"impl": "LogisticRegression(multinomial)", "C": em["algorithm"]["selected_C"], "class_weight": "balanced"},
                "selection": {"c_grid": em["algorithm"]["c_grid"], "rule": "验证集 macro-F1"},
                "label_definition": em["label_definition"],
                "vocab": {
                    "total": em["algorithm"]["vocab_size"],
                    "word": em["algorithm"]["word_vocab"],
                    "char": em["algorithm"]["char_vocab"],
                },
                "env": em["env"],
                "elapsed_seconds": em["elapsed_seconds"],
                "probe": em["probe"],
                "notes": em["notes"],
                "runtime": em["runtime"],
                "command": "python -m ml.train_emotion --version v1",
            },
        }
    )
    return specs