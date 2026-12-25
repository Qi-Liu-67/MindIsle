"""演示数据：仅在显式执行 `python app.py --seed-demo` 时写入，用于查看界面效果。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from ml.common import EMOTION_DISPLAY

from . import db

DEMO = [
    (5, "今天组会讲得不太顺，卡了两次，下来有点闷。", "sad", "manual", "其实准备了不少，只是紧张。"),
    (4, "下午和室友去操场走了两圈，风挺舒服的，心情松了点。", "happy", "auto", None),
    (2, "ddl 堆在一起，看到时间表就烦躁，晚上没怎么吃下饭。", "angry", "auto", None),
    (1, "没什么特别的事，上课、吃饭、写作业，一天就过去了。", "neutral", "manual", None),
    (0, "明天要交报告，有点担心自己做不好，但先把大纲写完了。", "fear", "auto", None),
]


def seed_demo() -> None:
    user = db.find_user(db.DEMO_USERNAME)
    if not user:
        print("[demo] 没有找到演示账号，跳过演示数据写入")
        return
    existing = db.query_one("SELECT COUNT(*) AS c FROM entries WHERE user_id = ?", (user["id"],))["c"]
    if existing:
        print(f"[demo] 演示账号已有 {existing} 条记录，跳过演示数据写入")
        return
    today = date.today()
    for offset, content, mood, source, note in DEMO:
        day = today - timedelta(days=offset)
        moment = datetime.combine(day, time(20, 30)).astimezone().isoformat(timespec="seconds")
        db.execute(
            "INSERT INTO entries (user_id, created_at, day, content, source, mood_label, mood_display, mood_source, note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user["id"], moment, day.isoformat(), content, "journal", mood, EMOTION_DISPLAY[mood], source, note),
        )
    print(f"[demo] 已为 {db.DEMO_USERNAME} 写入 {len(DEMO)} 条演示记录")
