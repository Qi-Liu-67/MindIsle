"""个人端：U01 首页 / U02 文本分析 / U03 分析结果 / U04 记录本 / U05 洞察 / U06 支持 / U07 设置。

个人端只展示建议标签、依据词与记录，不展示研究模型的分类分数（5.3 输出口径）。
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime, timedelta

from flask import Blueprint, Response, abort, g, jsonify, render_template, request, session, url_for
from werkzeug.security import check_password_hash

from ml.common import EMOTION_DISPLAY

from .. import db, services
from ..auth import require_user

bp = Blueprint("personal", __name__)


@bp.before_request
def _guard():
    return require_user()

MAX_CHARS = 500
JOURNAL_MAX_CHARS = 5000
MOOD_ORDER = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
WEEKDAYS = ["一", "二", "三", "四", "五", "六", "日"]

SUPPORT = {
    "hotlines": [
        {"name": "全国心理援助热线", "detail": "12356", "note": "国家卫健委统一号码，24 小时接听，以当地公布为准"},
        {"name": "希望 24 热线", "detail": "400-161-9995", "note": "24 小时心理危机干预，按语音提示转心理援助"},
        {"name": "北京心理危机研究与干预中心", "detail": "010-82951332", "note": "24 小时危机干预热线"},
        {"name": "紧急医疗与报警", "detail": "120 / 110", "note": "如果出现伤害自己的想法，请立刻联系身边可信任的人并就医"},
    ],
    "tools": [
        {"title": "4-7-8 呼吸", "desc": "吸气 4 秒、屏息 7 秒、呼气 8 秒，重复 4 轮，让身体先慢下来。", "action": "呼吸"},
        {"title": "命名情绪", "desc": "把此刻的感受写成一句话，越具体越好：发生了什么、身体哪里紧、想要什么。", "action": "去写一句"},
        {"title": "三件小事", "desc": "写下今天已完成的三件小事，哪怕是喝到一杯热水，帮助注意力回到可控范围。", "action": "去记录"},
        {"title": "延后决定", "desc": "情绪最强烈时不急着做决定，给自己 24 小时，再回来看这件事。", "action": None},
    ],
    "boundaries": [
        "MindIsle 只做文本层面的情绪线索整理，不提供诊断、不替代心理咨询或医疗建议。",
        "模型会误判，尤其是反讽、方言和极短文本；标签只是建议，以你的自我判断为准。",
        "如果低落、失眠、无价值感持续两周以上，建议联系学校心理中心或精神科门诊。",
    ],
}


# --------------------------------------------------------------------------
# 公共小工具
# --------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _uid() -> int:
    """当前登录用户编号：个人端所有读写都以此隔离。"""
    return g.user["id"]


def _greeting() -> str:
    hour = datetime.now().hour
    if hour < 5:
        return "夜深了，先照看一下自己"
    if hour < 11:
        return "早上好"
    if hour < 14:
        return "中午好"
    if hour < 18:
        return "下午好"
    return "晚上好"


def _weekday(d: date) -> str:
    return "周" + WEEKDAYS[d.weekday()]


def _daily_series(days: int = 7) -> list[dict]:
    today = date.today()
    start = today - timedelta(days=days - 1)
    rows = db.query(
        "SELECT * FROM entries WHERE user_id = ? AND day >= ? ORDER BY created_at",
        (_uid(), start.isoformat()),
    )
    by_day: dict[str, list[dict]] = {}
    for row in rows:
        by_day.setdefault(row["day"], []).append(row)

    series = []
    for i in range(days):
        current = start + timedelta(days=i)
        items = by_day.get(current.isoformat(), [])
        labelled = [x for x in items if x["mood_label"]]
        mood = (labelled or items)[-1]["mood_label"] if items else None
        series.append(
            {
                "day": current.isoformat(),
                "weekday": _weekday(current),
                "count": len(items),
                "mood": mood,
                "mood_display": EMOTION_DISPLAY.get(mood),
                "is_today": current == today,
            }
        )
    return series


def _streak() -> int:
    days = {row["day"] for row in db.query("SELECT DISTINCT day FROM entries WHERE user_id = ?", (_uid(),))}
    if not days:
        return 0
    cursor = date.today()
    if cursor.isoformat() not in days:
        cursor -= timedelta(days=1)
    total = 0
    while cursor.isoformat() in days:
        total += 1
        cursor -= timedelta(days=1)
    return total


def _dashboard() -> dict:
    today_iso = date.today().isoformat()
    today_rows = db.query(
        "SELECT * FROM entries WHERE user_id = ? AND day = ? ORDER BY created_at",
        (_uid(), today_iso),
    )
    labelled = [row for row in today_rows if row["mood_label"]]
    return {
        "greeting": _greeting(),
        "today_count": len(today_rows),
        "today_mood": EMOTION_DISPLAY.get(labelled[-1]["mood_label"]) if labelled else None,
        "today_mood_label": labelled[-1]["mood_label"] if labelled else None,
        "total": db.query_one("SELECT COUNT(*) AS c FROM entries WHERE user_id = ?", (_uid(),))["c"],
        "streak": _streak(),
        "week": _daily_series(7),
        "recent": db.query(
            "SELECT * FROM entries WHERE user_id = ? ORDER BY created_at DESC LIMIT 3",
            (_uid(),),
        ),
        "week_entries": db.query_one(
            "SELECT COUNT(*) AS c FROM entries WHERE user_id = ? AND day >= ?",
            (_uid(), (date.today() - timedelta(days=6)).isoformat()),
        )["c"],
    }


def _backfill_entry_scores(start_iso: str) -> None:
    """给窗口内还没有倾向值的记录本条目补算一次并落库。

    只在缺失时补，算过就不再推理，避免每次打开洞察页重复计算；
    少于 15 字的条目保持为空（与文本分析“线索不足不给分数”的口径一致）。
    """
    rows = db.query(
        "SELECT id, content FROM entries "
        "WHERE user_id = ? AND day >= ? AND depression_pct IS NULL",
        (_uid(), start_iso),
    )
    for row in rows:
        text = (row["content"] or "").strip()
        if len(text) < services.DEPRESSION_MIN_CHARS:
            continue
        pct = services.depression_screen(text).get("pct")
        if pct is not None:
            db.execute("UPDATE entries SET depression_pct = ? WHERE id = ?", (pct, row["id"]))


def _depression_trend(days: int) -> dict:
    """所选天数内记录本条目的倾向值序列：一条记录一个点，横轴按记录顺序而不是日期。

    只取有分数的记录（保存时算好，旧记录首次打开本页补算）；
    少于 15 字没有分数的条目不占序号，曲线因此保持连续。
    """
    start_iso = (date.today() - timedelta(days=days - 1)).isoformat()

    _backfill_entry_scores(start_iso)

    rows = db.query(
        "SELECT day, depression_pct FROM entries "
        "WHERE user_id = ? AND day >= ? AND depression_pct IS NOT NULL "
        "ORDER BY day, created_at, id",
        (_uid(), start_iso),
    )

    total = len(rows)
    points = [
        {
            "index": i,
            "label": str(i),
            "day": row["day"],
            "pct": int(row["depression_pct"]),
            "is_latest": i == total,
        }
        for i, row in enumerate(rows, start=1)
    ]

    valid = [p["pct"] for p in points]
    runtime = services.depression_runtime()
    return {
        "points": points,
        "threshold_pct": round(runtime["threshold"] * 100),
        "has_data": bool(valid),
        "avg": round(sum(valid) / len(valid)) if valid else None,
        "max": max(valid) if valid else None,
        "days": days,
    }


def _insights(days: int) -> dict:
    days = days if days in (7, 30, 90) else 30
    start = (date.today() - timedelta(days=days - 1)).isoformat()
    rows = db.query(
        "SELECT * FROM entries WHERE user_id = ? AND day >= ? ORDER BY created_at",
        (_uid(), start),
    )
    labelled = [row for row in rows if row["mood_label"] in EMOTION_DISPLAY]
    counts: dict[str, int] = {}
    for row in labelled:
        counts[row["mood_label"]] = counts.get(row["mood_label"], 0) + 1
    base = max(len(labelled), 1)
    distribution = [
        {
            "label": label,
            "display": EMOTION_DISPLAY[label],
            "count": counts[label],
            "pct": round(counts[label] * 100 / base),
        }
        for label in sorted(counts, key=lambda key: -counts[key])
    ]

    week_start = (date.today() - timedelta(days=6)).isoformat()
    prev_start = (date.today() - timedelta(days=13)).isoformat()
    this_week = sum(1 for row in rows if row["day"] >= week_start)
    last_week = sum(1 for row in rows if prev_start <= row["day"] < week_start)

    return {
        "days": days,
        "total": len(rows),
        "labelled": len(labelled),
        "days_recorded": len({row["day"] for row in rows}),
        "streak": _streak(),
        "avg_chars": round(sum(len(row["content"]) for row in rows) / len(rows)) if rows else 0,
        "manual": sum(1 for row in labelled if row["mood_source"] == "manual"),
        "auto": sum(1 for row in labelled if row["mood_source"] == "auto"),
        "distribution": distribution,
        "top": distribution[0] if distribution else None,
        "series": _daily_series(14),
        "this_week": this_week,
        "last_week": last_week,
        "trend": _depression_trend(days),
        "empty": not rows,
    }


# --------------------------------------------------------------------------
# 页面
# --------------------------------------------------------------------------

@bp.get("/")
def index():
    return render_template(
        "index.html",
        page="home",
        section="个人端",
        page_title="首页",
        page_sub="先看今天的自己，再决定要不要写点什么",
        data=_dashboard(),
    )


@bp.get("/analyze")
def analyze_page():
    return render_template(
        "analyze.html",
        page="analyze",
        section="个人端",
        page_title="文本分析",
        page_sub="写下一段此刻的心情，得到可核对的建议标签",
        max_chars=MAX_CHARS,
        settings=db.settings(_uid()),
    )


@bp.get("/result/<int:analysis_id>")
def result_page(analysis_id: int):
    row = db.query_one("SELECT * FROM analyses WHERE id = ? AND user_id = ?", (analysis_id, _uid()))
    if not row:
        abort(404)
    payload = json.loads(row["payload"])
    return render_template(
        "result.html",
        page="analyze",
        section="个人端",
        page_title="分析结果",
        page_sub="标签只是建议，点一下就能回到原句",
        analysis=row,
        result=payload,
        blob={"analysis_id": analysis_id, "text": row["text"], "result": payload},
        moods=[{"label": label, "display": EMOTION_DISPLAY[label]} for label in MOOD_ORDER],
        saved=row["saved_entry_id"] is not None,
    )


@bp.get("/journal")
def journal_page():
    mood = request.args.get("mood") or ""
    rows = db.query(
        "SELECT * FROM entries WHERE user_id = ? ORDER BY created_at DESC",
        (_uid(),),
    )
    if mood in EMOTION_DISPLAY:
        rows = [row for row in rows if row["mood_label"] == mood]
    return render_template(
        "journal.html",
        page="journal",
        section="个人端",
        page_title="记录本",
        page_sub="你自己写下的内容，才是判断情绪的主要依据",
        rows=rows,
        mood=mood,
        moods=[{"label": label, "display": EMOTION_DISPLAY[label]} for label in MOOD_ORDER],
        settings=db.settings(_uid()),
        stats=db.personal_stats(_uid()),
    )


@bp.get("/insights")
def insights_page():
    days = request.args.get("days", type=int) or 30
    return render_template(
        "insights.html",
        page="insights",
        section="个人端",
        page_title="洞察",
        page_sub="只用你自己记录本里的记录做统计，倾向值由记录内容算出",
        data=_insights(days),
    )


@bp.get("/support")
def support_page():
    return render_template(
        "support.html",
        page="support",
        section="个人端",
        page_title="支持",
        page_sub="当情绪超过自己可以消化的范围时，可以就近求助",
        support=SUPPORT,
    )


@bp.get("/settings")
def settings_page():
    return render_template(
        "settings.html",
        page="settings",
        section="个人端",
        page_title="设置",
        page_sub="控制保存、导出与本地数据",
        settings=db.settings(_uid()),
        stats=db.personal_stats(_uid()),
        runtime=services.emotion_runtime(),
    )


# --------------------------------------------------------------------------
# 接口
# --------------------------------------------------------------------------

@bp.post("/api/analysis")
def api_analysis():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "status": "empty", "message": "还没有内容，先写一句也可以"}), 400

    result = services.analyze(text)
    if result["status"] == "too_long":
        return jsonify({"ok": False, "status": "too_long", "message": result["message"], "char_count": result["char_count"]}), 200

    # 个人端展示抑郁倾向线索（只有结论与相关表达，不写入分数）
    result["depression"] = services.depression_screen(text)

    analysis_id = db.execute(
        "INSERT INTO analyses (user_id, created_at, status, char_count, text, excerpt, payload) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            _uid(),
            _now_iso(),
            result["status"],
            result["char_count"],
            text,
            text[:60] + ("…" if len(text) > 60 else ""),
            json.dumps(result, ensure_ascii=False),
        ),
    )
    return jsonify({"ok": True, "analysis_id": analysis_id, "status": result["status"], "redirect": f"/result/{analysis_id}"})


@bp.post("/api/entries")
def api_create_entry():
    payload = request.get_json(silent=True) or {}
    content = (payload.get("content") or "").strip()
    if not content:
        return jsonify({"ok": False, "message": "内容不能为空"}), 400
    if len(content) > JOURNAL_MAX_CHARS:
        return jsonify({"ok": False, "message": f"单条记录最多 {JOURNAL_MAX_CHARS} 字"}), 400

    mood = payload.get("mood_label")
    if mood not in EMOTION_DISPLAY:
        mood = None
    mood_source = payload.get("mood_source")
    if mood is None:
        mood_source = "none"
    elif mood_source not in ("auto", "manual"):
        mood_source = "manual"

    day = payload.get("day") or date.today().isoformat()
    try:
        day = datetime.strptime(day, "%Y-%m-%d").date().isoformat()
    except ValueError:
        day = date.today().isoformat()

    # 记录本条目也留一份倾向值：洞察页在没有文本分析的日子回落到它
    depression_pct = services.depression_screen(content).get("pct")

    entry_id = db.execute(
        "INSERT INTO entries (user_id, created_at, day, content, source, mood_label, mood_display, mood_source, note, analysis_id, depression_pct) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            _uid(),
            _now_iso(),
            day,
            content,
            payload.get("source") or "journal",
            mood,
            EMOTION_DISPLAY.get(mood),
            mood_source,
            (payload.get("note") or "").strip() or None,
            payload.get("analysis_id"),
            depression_pct,
        ),
    )
    analysis_id = payload.get("analysis_id")
    if analysis_id:
        db.execute(
            "UPDATE analyses SET saved_entry_id = ? WHERE id = ? AND user_id = ?",
            (entry_id, analysis_id, _uid()),
        )
    return jsonify({"ok": True, "entry_id": entry_id})


@bp.delete("/api/entries/<int:entry_id>")
def api_delete_entry(entry_id: int):
    row = db.query_one("SELECT id FROM entries WHERE id = ? AND user_id = ?", (entry_id, _uid()))
    if not row:
        return jsonify({"ok": False, "message": "记录不存在"}), 404
    db.execute("DELETE FROM entries WHERE id = ? AND user_id = ?", (entry_id, _uid()))
    db.execute(
        "UPDATE analyses SET saved_entry_id = NULL WHERE saved_entry_id = ? AND user_id = ?",
        (entry_id, _uid()),
    )
    return jsonify({"ok": True})


@bp.get("/api/entries/export")
def api_export_entries():
    fmt = (request.args.get("format") or "csv").lower()
    include_text = request.args.get("include_text") == "1"
    rows = db.query(
        "SELECT * FROM entries WHERE user_id = ? ORDER BY created_at",
        (_uid(),),
    )

    records = []
    for row in rows:
        item = {
            "编号": row["id"],
            "日期": row["day"],
            "时间": row["created_at"][11:16],
            "感受": row["mood_display"] or "未标注",
            "标签来源": {"auto": "模型建议", "manual": "手动选择", "none": "未标注"}.get(row["mood_source"], "未标注"),
            "字数": len(row["content"]),
        }
        if include_text:
            item["原文"] = row["content"]
            item["备注"] = row["note"] or ""
        records.append(item)

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    meta = {"导出时间": _now_iso(), "包含原文": include_text, "记录数": len(records)}
    if fmt == "json":
        body = json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=2)
        return Response(
            body,
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="mindisle-entries-{stamp}.json"'},
        )

    buffer = io.StringIO()
    headers = list(records[0].keys()) if records else ["编号", "日期", "时间", "感受", "标签来源", "字数"]
    writer = csv.DictWriter(buffer, fieldnames=headers)
    writer.writeheader()
    writer.writerows(records)
    return Response(
        "\ufeff" + buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="mindisle-entries-{stamp}.csv"'},
    )


@bp.get("/api/insights")
def api_insights():
    days = request.args.get("days", type=int) or 30
    return jsonify({"ok": True, "data": _insights(days)})


@bp.post("/api/settings")
def api_settings():
    payload = request.get_json(silent=True) or {}
    updates = {
        key: "1" if value in (True, 1, "1", "true", "on") else "0"
        for key, value in payload.items()
        if key in db.DEFAULT_SETTINGS
    }
    return jsonify({"ok": True, "settings": db.save_settings(_uid(), updates)})


@bp.post("/api/data/reset")
def api_reset():
    db.execute("DELETE FROM entries WHERE user_id = ?", (_uid(),))
    db.execute("DELETE FROM analyses WHERE user_id = ?", (_uid(),))
    return jsonify({"ok": True})


@bp.post("/api/account/delete")
def api_delete_account():
    """注销当前账号：校验密码后删除账号及其全部个人数据。"""
    payload = request.get_json(silent=True) or {}
    password = payload.get("password") or ""

    user = db.find_user(g.user["username"])
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"ok": False, "message": "密码不正确，账号未注销"}), 400
    if user["username"].lower() == db.DEMO_USERNAME:
        return jsonify({"ok": False, "message": "内置演示账号不能注销，可先注册自己的账号"}), 400

    db.delete_user(user["id"])
    session.clear()
    return jsonify(
        {
            "ok": True,
            "redirect": url_for("auth.login", deleted=1),
            "message": "账号已注销，本机数据已删除",
        }
    )
