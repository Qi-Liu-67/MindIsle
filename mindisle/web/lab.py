"""研究端：R01 数据集 / R02 模型训练 / R03 分类实验 / R04 评估复核。

研究端页面上的指标、混淆矩阵与样本列表全部读自 models/ 产物与测试集预测文件；
复核备注只写入备注字段，原标签保持不可变。
"""

from __future__ import annotations

import json
from datetime import datetime

from flask import Blueprint, abort, g, jsonify, render_template, request

from ml.common import EMOTION_DISPLAY

from .. import db, services
from ..auth import load_user

bp = Blueprint("lab", __name__, url_prefix="/lab")


@bp.before_request
def _guard():
    """研究端与个人端分离：不要求登录，只把可选身份放进 g 里供复核记录使用。"""
    g.user = load_user()

CELL_LABELS = {
    "fn": "漏判（真实有倾向，模型判无）",
    "fp": "误报（真实无倾向，模型判有）",
    "all": "全部误判",
}
MODEL_LABELS = {"logreg": "逻辑回归", "linsvm": "线性 SVM", "default": "情绪分类器"}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sync_runs() -> list[dict]:
    for spec in services.run_specs():
        db.execute(
            "INSERT INTO runs (artifact, version, model, dataset_version, threshold, metrics_json, config_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(artifact, version, model) DO UPDATE SET "
            "dataset_version = excluded.dataset_version, threshold = excluded.threshold, "
            "metrics_json = excluded.metrics_json, config_json = excluded.config_json, created_at = excluded.created_at",
            (
                spec["artifact"],
                spec["version"],
                spec["model"],
                spec["dataset_version"],
                spec["threshold"],
                json.dumps(spec["metrics"], ensure_ascii=False),
                json.dumps(spec["config"], ensure_ascii=False),
                spec["created_at"],
            ),
            path=db.RESEARCH_DB,
        )
    return _runs()


def _runs() -> list[dict]:
    rows = db.query("SELECT * FROM runs ORDER BY id", path=db.RESEARCH_DB)
    out = []
    for row in rows:
        row["metrics"] = json.loads(row.pop("metrics_json"))
        row["config"] = json.loads(row.pop("config_json"))
        row["label"] = f"{row['config']['title']} · {MODEL_LABELS.get(row['model'], row['model'])}"
        out.append(row)
    return out


def _cases_table(run: dict) -> int:
    """首次打开复核页时，把测试集预测落成可复核样本。"""
    if run["artifact"] != services.DEPRESSION:
        return 0
    existing = db.query_one("SELECT COUNT(*) AS c FROM review_cases WHERE run_id = ?", (run["id"],), path=db.RESEARCH_DB)["c"]
    if existing:
        return existing

    texts = services.depression_text_map()
    rows = []
    for pred in services.predictions(services.DEPRESSION, run["version"]):
        sample_id = pred["sample_id"]
        text = texts.get(sample_id)
        if not text:
            continue
        true_label = int(pred["true_label"])
        pred_label = int(pred[f"{run['model']}_pred"])
        score = float(pred[f"{run['model']}_score"])
        cell = {(1, 1): "tp", (0, 1): "fp", (0, 0): "tn", (1, 0): "fn"}[(true_label, pred_label)]
        rows.append((run["id"], sample_id, cell, text, true_label, pred_label, score))
    db.executemany(
        "INSERT OR IGNORE INTO review_cases (run_id, sample_id, cell, text, true_label, pred_label, score) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
        path=db.RESEARCH_DB,
    )
    return len(rows)


def _case_stats(run_id: int) -> dict:
    rows = db.query(
        "SELECT cell, COUNT(*) AS c FROM review_cases WHERE run_id = ? GROUP BY cell",
        (run_id,),
        path=db.RESEARCH_DB,
    )
    cells = {key: 0 for key in ("tp", "fp", "tn", "fn")}
    for row in rows:
        cells[row["cell"]] = row["c"]
    reviewed = db.query_one(
        "SELECT COUNT(*) AS c FROM review_cases WHERE run_id = ? AND status != 'pending'",
        (run_id,),
        path=db.RESEARCH_DB,
    )["c"]
    pending = db.query_one(
        "SELECT COUNT(*) AS c FROM review_cases WHERE run_id = ? AND status = 'pending'",
        (run_id,),
        path=db.RESEARCH_DB,
    )["c"]
    return {"cells": cells, "reviewed": reviewed, "pending": pending}


# --------------------------------------------------------------------------
# 页面
# --------------------------------------------------------------------------

@bp.get("/datasets")
def datasets_page():
    return render_template(
        "lab_datasets.html",
        page="lab_datasets",
        section="研究端",
        page_title="数据集",
        page_sub="数据来源、去重口径与标签定义",
        datasets=services.datasets(),
        display=EMOTION_DISPLAY,
    )


@bp.get("/training")
def training_page():
    runs = _sync_runs()
    selected_id = request.args.get("run", type=int) or (runs[0]["id"] if runs else 0)
    selected = next((run for run in runs if run["id"] == selected_id), runs[0] if runs else None)
    return render_template(
        "lab_training.html",
        page="lab_training",
        section="研究端",
        page_title="模型训练",
        page_sub="已落盘模型的训练配置、选参与测试集指标",
        runs=runs,
        selected=selected,
        display=EMOTION_DISPLAY,
    )


@bp.get("/experiments")
def experiments_page():
    model = request.args.get("model") if request.args.get("model") in ("logreg", "linsvm") else "logreg"
    runs = _sync_runs()
    dp_run = next((run for run in runs if run["artifact"] == services.DEPRESSION and run["model"] == model), None)
    em_run = next((run for run in runs if run["artifact"] == services.EMOTION), None)
    return render_template(
        "lab_experiments.html",
        page="lab_experiments",
        section="研究端",
        page_title="分类实验",
        page_sub="混淆矩阵、分类指标与单条试算",
        model=model,
        dp_run=dp_run,
        em_run=em_run,
        display=EMOTION_DISPLAY,
    )


@bp.get("/review")
def review_page():
    runs = _sync_runs()
    reviewable = [run for run in runs if run["artifact"] == services.DEPRESSION]
    if not reviewable:
        abort(404)
    selected_id = request.args.get("run", type=int) or reviewable[0]["id"]
    selected = next((run for run in reviewable if run["id"] == selected_id), reviewable[0])
    _cases_table(selected)

    cell = request.args.get("cell") or "fn"
    if cell not in CELL_LABELS:
        cell = "fn"
    page_no = max(request.args.get("page", type=int) or 1, 1)
    per_page = 20
    where = "run_id = ?" + (" AND cell = ?" if cell != "all" else "")
    args = (selected["id"],) if cell == "all" else (selected["id"], cell)
    total = db.query_one(f"SELECT COUNT(*) AS c FROM review_cases WHERE {where}", args, path=db.RESEARCH_DB)["c"]
    cases = db.query(
        f"SELECT * FROM review_cases WHERE {where} ORDER BY id LIMIT ? OFFSET ?",
        args + (per_page, (page_no - 1) * per_page),
        path=db.RESEARCH_DB,
    )
    pages = max((total + per_page - 1) // per_page, 1)
    return render_template(
        "lab_review.html",
        page="lab_review",
        section="研究端",
        page_title="评估复核",
        page_sub="回看误判样本，备注只作研究记录，不修改原标签",
        runs=reviewable,
        selected=selected,
        cell=cell,
        cell_labels=CELL_LABELS,
        cases=cases,
        stats=_case_stats(selected["id"]),
        page_no=page_no,
        pages=pages,
        total=total,
    )


# --------------------------------------------------------------------------
# 接口
# --------------------------------------------------------------------------

@bp.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "message": "请输入待试算文本"}), 400
    if len(text) > 2000:
        return jsonify({"ok": False, "message": "单条试算最多 2000 字"}), 400
    model = payload.get("model") if payload.get("model") in ("logreg", "linsvm") else "logreg"
    return jsonify({"ok": True, "result": services.predict(text, model)})


@bp.post("/api/cases/<int:case_id>")
def api_update_case(case_id: int):
    row = db.query_one("SELECT * FROM review_cases WHERE id = ?", (case_id,), path=db.RESEARCH_DB)
    if not row:
        return jsonify({"ok": False, "message": "样本不存在"}), 404
    payload = request.get_json(silent=True) or {}
    note = (payload.get("note") or "").strip()[:500]
    status = payload.get("status")
    if status not in ("pending", "reviewed", "kept"):
        status = "reviewed" if note else "pending"
    # 只更新备注与复核状态；true_label / pred_label / score 保持原值
    # 研究端免登录，未登录时复核人记为「访客」
    reviewer = g.get("user") or {}
    db.execute(
        "UPDATE review_cases SET note = ?, status = ?, reviewed_at = ?, reviewer_id = ?, reviewer = ? WHERE id = ?",
        (
            note or None,
            status,
            _now_iso(),
            reviewer.get("id"),
            reviewer.get("display_name") or "访客",
            case_id,
        ),
        path=db.RESEARCH_DB,
    )
    updated = db.query_one("SELECT * FROM review_cases WHERE id = ?", (case_id,), path=db.RESEARCH_DB)
    return jsonify({"ok": True, "case": updated, "message": "备注已保存，原标签与模型分数不变"})


@bp.post("/api/runs/sync")
def api_sync_runs():
    runs = _sync_runs()
    return jsonify({"ok": True, "count": len(runs), "message": f"已同步 {len(runs)} 条训练记录"})
