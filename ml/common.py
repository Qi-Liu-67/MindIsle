"""数据路径、读取、去重去污、分句与版本指纹。

对应方案：
- 5.1 数据与训练：核实标签含义，先去重再划分，词表只在训练集拟合；
- 7.1 数据关系：数据版本固定划分，禁止跨集重复。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

EMOTION_DIR = DATA_DIR / "BERT"
DEPRESSION_DIR = DATA_DIR / "DepGLM"

# 6 类语料标签 -> 个人端展示名。展示名只用于界面，不参与训练。
EMOTION_LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_DISPLAY = {
    "angry": "烦躁",
    "fear": "担忧",
    "happy": "愉快",
    "neutral": "平淡",
    "sad": "低落",
    "surprise": "意外",
}

# 抑郁倾向二分类的正类定义：语料原始 0-3 级中 >=1 视为存在倾向信号。
DEPRESSION_POSITIVE_FROM = 1


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def clean_text(text: str) -> str:
    """训练侧清洗：折叠空白，不动字词，保证与推理侧口径一致。"""
    if text is None:
        return ""
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[\r\t]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def sample_id(prefix: str, index: int) -> str:
    """稳定样本编号：与源文件行序绑定，便于研究端按编号回查原文。"""
    return f"{prefix}{index:06d}"


# --------------------------------------------------------------------------
# 情绪语料（JSON 数组：id / content / label）
# --------------------------------------------------------------------------

def _load_emotion_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    for item in raw:
        text = clean_text(item.get("content", ""))
        label = str(item.get("label", "")).strip()
        if not text:
            continue
        rows.append({"id": int(item.get("id", 0)), "text": text, "label": label})
    rows_raw = len(raw)
    return rows, rows_raw


def load_emotion_splits() -> dict:
    """读取 6 类情绪语料，做集内去重与跨集去污。

    去污优先级：test > eval > train，即保留下游集合、删除上游集合中的重复项，
    避免同一文本同时出现在训练与测试集（5.1 禁止跨集重复）。
    """
    raw = {
        "train": _load_emotion_json(EMOTION_DIR / "usual_train.txt"),
        "eval": _load_emotion_json(EMOTION_DIR / "usual_eval_labeled.txt"),
        "test": _load_emotion_json(EMOTION_DIR / "usual_test_labeled.txt"),
    }
    stats = {}
    for name, (rows, rows_raw) in raw.items():
        stats[name] = {
            "rows_raw": rows_raw,
            "empty_dropped": rows_raw - len(rows),
            "dup_dropped": 0,
            "cross_dropped": 0,
        }
    raw = {name: rows for name, (rows, _) in raw.items()}

    def dedupe(rows: list[dict], name: str) -> list[dict]:
        seen, out = set(), []
        for row in rows:
            if row["text"] in seen:
                stats[name]["dup_dropped"] += 1
                continue
            seen.add(row["text"])
            out.append(row)
        return out

    test = dedupe(raw["test"], "test")
    eval_ = dedupe(raw["eval"], "eval")
    train = dedupe(raw["train"], "train")

    test_texts = {r["text"] for r in test}
    eval_texts = {r["text"] for r in eval_}

    def drop_cross(rows: list[dict], name: str, banned: set) -> list[dict]:
        out = []
        for row in rows:
            if row["text"] in banned:
                stats[name]["cross_dropped"] += 1
                continue
            out.append(row)
        return out

    eval_ = drop_cross(eval_, "eval", test_texts)
    train = drop_cross(train, "train", test_texts | eval_texts)

    unknown = sorted({r["label"] for split in (train, eval_, test) for r in split} - set(EMOTION_LABELS))
    if unknown:
        raise ValueError(f"情绪语料出现未定义标签：{unknown}")

    splits = {"train": train, "eval": eval_, "test": test}
    for name, rows in splits.items():
        rows.sort(key=lambda r: r["id"])
        stats[name]["rows_kept"] = len(rows)
    return {"splits": splits, "stats": stats}


# --------------------------------------------------------------------------
# 抑郁语料（CSV：post_text + label）
# --------------------------------------------------------------------------

_LEVEL_RE = re.compile(r"Label\s*:\s*([0-3])")


def _parse_depression_csv(path: Path, reason_col: str | None = None) -> list[dict]:
    import csv

    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = [f.strip() for f in reader.fieldnames or []]
        label_key = next((k for k in fields if k.lower() == "label"), None)
        text_key = next((k for k in fields if k.lower() == "post_text"), None)
        if not label_key or not text_key:
            raise ValueError(f"{path.name} 缺少 post_text/label 列：{fields}")
        for i, item in enumerate(reader):
            text = clean_text(item.get(text_key, ""))
            raw_label = (item.get(label_key) or "").strip()
            m = _LEVEL_RE.match(raw_label)
            level = int(m.group(1)) if m else int(float(raw_label))
            if not text:
                continue
            rows.append(
                {
                    "id": sample_id("D", i),
                    "row_index": i,
                    "text": text,
                    "level": level,
                    # 说明列含标签原文，绝不能作为特征，仅在数据核查中统计
                    "reason": (item.get(reason_col) or "") if reason_col else "",
                }
            )
    return rows


def load_depression_splits() -> dict:
    """读取抑郁语料。DW 用整数标签，MIDDI 带 Label/Reasoning 说明列。

    只用 post_text 作为特征；reasoning 含标签信息，作为泄漏源剔除（5.1 / 7.1）。
    """
    dw_train = _parse_depression_csv(DEPRESSION_DIR / "DW" / "train.csv")
    dw_test = _parse_depression_csv(DEPRESSION_DIR / "DW" / "test.csv")
    mid_train = _parse_depression_csv(DEPRESSION_DIR / "MIDDI" / "train.csv", reason_col="Label")
    mid_test = _parse_depression_csv(DEPRESSION_DIR / "MIDDI" / "test.csv", reason_col="Label")

    stats = {}
    for name, rows in (("train", dw_train), ("test", dw_test)):
        stats[name] = {"rows_raw": len(rows), "dup_dropped": 0, "cross_dropped": 0}

    def dedupe(rows: list[dict], name: str) -> list[dict]:
        seen, out = set(), []
        for row in rows:
            if row["text"] in seen:
                stats[name]["dup_dropped"] += 1
                continue
            seen.add(row["text"])
            out.append(row)
        return out

    test = dedupe(dw_test, "test")
    train = dedupe(dw_train, "train")
    test_texts = {r["text"] for r in test}
    kept = []
    for row in train:
        if row["text"] in test_texts:
            stats["train"]["cross_dropped"] += 1
            continue
        kept.append(row)
    train = kept

    for name, rows in (("train", train), ("test", test)):
        stats[name]["rows_kept"] = len(rows)

    # 分级说明与 DW/MIDDI 一致性核查（仅统计，不参与训练）
    level_dist = {str(k): 0 for k in range(4)}
    for row in mid_train + mid_test:
        level_dist[str(row["level"])] += 1
    dw_mid_same_text = {r["text"] for r in dw_train} == {r["text"] for r in mid_train}

    splits = {"train": train, "test": test}
    for name, rows in splits.items():
        rows.sort(key=lambda r: r["row_index"])
        for row in rows:
            row["label"] = 1 if row["level"] >= DEPRESSION_POSITIVE_FROM else 0
        stats[name]["positive"] = sum(r["label"] for r in rows)
        stats[name]["positive_rate"] = round(stats[name]["positive"] / max(len(rows), 1), 4)

    notes = {
        "level_definition": "原始标签 0-3 为语料自带分级，本实验正类定义为 >=1（存在倾向信号）",
        "level_distribution": level_dist,
        "dw_mid_same_text": dw_mid_same_text,
        "reasoning_excluded": "MIDDI 的 Label/Reasoning 列含标签原文，已排除，仅作人工核查参考",
        "author_id_available": False,
        "leakage_disclosure": "语料无作者编号，无法按作者划分，同一作者的多条帖子可能跨集出现，需在报告中披露",
    }
    return {"splits": splits, "stats": stats, "notes": notes}


# --------------------------------------------------------------------------
# 分句：只在标点处切分，保留原文偏移（U03 点击标签定位原句）
# --------------------------------------------------------------------------

_SENT_END = re.compile(r"[。！？!?；;\n…~]+")


def split_sentences(text: str) -> list[dict]:
    """返回 [{"start", "end", "text"}]，偏移相对原文，超出标点前后的空白不纳入。"""
    spans = []
    cursor = 0
    for m in _SENT_END.finditer(text):
        spans.append((cursor, m.end()))
        cursor = m.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))

    out = []
    for start, end in spans:
        seg = text[start:end]
        stripped = seg.strip()
        if not stripped:
            continue
        lead = len(seg) - len(seg.lstrip())
        s = start + lead
        out.append({"start": s, "end": s + len(stripped), "text": stripped})
    return out


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def env_versions() -> dict:
    import sklearn

    try:
        import jieba

        jieba_version = getattr(jieba, "__version__", "0.42.1")
    except Exception:  # pragma: no cover
        jieba_version = "missing"
    import numpy

    return {
        "python": os.sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "jieba": jieba_version,
        "numpy": numpy.__version__,
    }
