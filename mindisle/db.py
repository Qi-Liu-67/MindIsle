"""SQLite 持久化：账号、个人库与研究库分文件存放。

- 个人库（personal.db）：users、entries、analyses、settings，全部按 user_id 隔离；
- 研究库（research.db）：runs、review_cases，供研究端页面读写；
- 旧版单用户库在启动时自动迁移到内置演示账号，不会丢数据。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from werkzeug.security import generate_password_hash

ROOT = Path(__file__).resolve().parent.parent
INSTANCE_DIR = ROOT / "instance"
PERSONAL_DB = INSTANCE_DIR / "personal.db"
RESEARCH_DB = INSTANCE_DIR / "research.db"

DEMO_USERNAME = "demo"
DEMO_PASSWORD = "mindisle123"

PERSONAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    day TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'journal',
    mood_label TEXT,
    mood_display TEXT,
    mood_source TEXT NOT NULL DEFAULT 'none',
    note TEXT,
    analysis_id INTEGER,
    depression_pct INTEGER
);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    text TEXT NOT NULL,
    excerpt TEXT NOT NULL,
    payload TEXT NOT NULL,
    saved_entry_id INTEGER
);

CREATE TABLE IF NOT EXISTS settings (
    user_id INTEGER NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);
"""

RESEARCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact TEXT NOT NULL,
    version TEXT NOT NULL,
    model TEXT NOT NULL,
    dataset_version TEXT,
    threshold REAL,
    metrics_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    created_at TEXT,
    UNIQUE(artifact, version, model)
);

CREATE TABLE IF NOT EXISTS review_cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    sample_id TEXT NOT NULL,
    cell TEXT NOT NULL,
    text TEXT NOT NULL,
    true_label INTEGER NOT NULL,
    pred_label INTEGER NOT NULL,
    score REAL,
    note TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    reviewed_at TEXT,
    reviewer_id INTEGER,
    reviewer TEXT,
    UNIQUE(run_id, sample_id)
);
"""

# 索引在建表与旧库补列之后创建，避免旧库缺少 user_id 列时报错
INDEXES = {
    PERSONAL_DB: (
        "CREATE INDEX IF NOT EXISTS idx_entries_user_day ON entries(user_id, day)",
        "CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id)",
    ),
    RESEARCH_DB: ("CREATE INDEX IF NOT EXISTS idx_review_cell ON review_cases(run_id, cell)",),
}

DEFAULT_SETTINGS = {
    "auto_save_after_analysis": "0",
    "export_without_text": "1",
    "show_evidence_terms": "1",
}


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate(conn: sqlite3.Connection) -> None:
    """把单用户旧库补齐为多用户结构，已有记录归到 user_id = 0，稍后绑到演示账号。"""
    entry_cols = _columns(conn, "entries")
    if entry_cols and "user_id" not in entry_cols:
        conn.execute("ALTER TABLE entries ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
    if entry_cols and "depression_pct" not in entry_cols:
        conn.execute("ALTER TABLE entries ADD COLUMN depression_pct INTEGER")

    analysis_cols = _columns(conn, "analyses")
    if analysis_cols and "user_id" not in analysis_cols:
        conn.execute("ALTER TABLE analyses ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")

    settings_cols = _columns(conn, "settings")
    if settings_cols and "user_id" not in settings_cols:
        conn.execute("ALTER TABLE settings RENAME TO settings_legacy")
        conn.execute(
            "CREATE TABLE settings (user_id INTEGER NOT NULL, key TEXT NOT NULL, "
            "value TEXT NOT NULL, PRIMARY KEY (user_id, key))"
        )
        conn.execute("INSERT OR IGNORE INTO settings (user_id, key, value) SELECT 0, key, value FROM settings_legacy")
        conn.execute("DROP TABLE settings_legacy")

    case_cols = _columns(conn, "review_cases")
    if case_cols and "reviewer" not in case_cols:
        conn.execute("ALTER TABLE review_cases ADD COLUMN reviewer_id INTEGER")
        conn.execute("ALTER TABLE review_cases ADD COLUMN reviewer TEXT")


def init() -> None:
    for path, schema in ((PERSONAL_DB, PERSONAL_SCHEMA), (RESEARCH_DB, RESEARCH_SCHEMA)):
        conn = _connect(path)
        try:
            conn.executescript(schema)
            _migrate(conn)
            for statement in INDEXES[path]:
                conn.execute(statement)
            conn.commit()
        finally:
            conn.close()
    _ensure_demo_user()


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _ensure_demo_user() -> int:
    """首次启动创建内置演示账号，并把旧版无归属的数据接过来。"""
    row = query_one("SELECT id FROM users WHERE username = ?", (DEMO_USERNAME,))
    if row:
        uid = row["id"]
    else:
        uid = execute(
            "INSERT INTO users (username, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (DEMO_USERNAME, "演示账号", generate_password_hash(DEMO_PASSWORD, method="pbkdf2:sha256"), _now_iso()),
        )
    execute("UPDATE entries SET user_id = ? WHERE user_id = 0", (uid,))
    execute("UPDATE OR IGNORE analyses SET user_id = ? WHERE user_id = 0", (uid,))
    execute("UPDATE OR IGNORE settings SET user_id = ? WHERE user_id = 0", (uid,))
    for key, value in DEFAULT_SETTINGS.items():
        execute("INSERT OR IGNORE INTO settings (user_id, key, value) VALUES (?, ?, ?)", (uid, key, value))
    return uid


def query(sql: str, args: tuple = (), path: Path = PERSONAL_DB) -> list[dict]:
    conn = _connect(path)
    try:
        return [dict(row) for row in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def query_one(sql: str, args: tuple = (), path: Path = PERSONAL_DB) -> dict | None:
    conn = _connect(path)
    try:
        row = conn.execute(sql, args).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def execute(sql: str, args: tuple = (), path: Path = PERSONAL_DB) -> int:
    conn = _connect(path)
    try:
        cursor = conn.execute(sql, args)
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def executemany(sql: str, rows: list[tuple], path: Path = PERSONAL_DB) -> None:
    if not rows:
        return
    conn = _connect(path)
    try:
        conn.executemany(sql, rows)
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# 账号
# --------------------------------------------------------------------------

def create_user(username: str, password_hash: str, display_name: str | None = None) -> int:
    uid = execute(
        "INSERT INTO users (username, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
        (username, display_name or username, password_hash, _now_iso()),
    )
    for key, value in DEFAULT_SETTINGS.items():
        execute("INSERT OR IGNORE INTO settings (user_id, key, value) VALUES (?, ?, ?)", (uid, key, value))
    return uid


def find_user(username: str) -> dict | None:
    return query_one("SELECT * FROM users WHERE username = ?", (username,))


def user_by_id(user_id: int) -> dict | None:
    return query_one(
        "SELECT id, username, display_name, created_at, last_login_at FROM users WHERE id = ?",
        (user_id,),
    )


def set_last_login(user_id: int) -> None:
    execute("UPDATE users SET last_login_at = ? WHERE id = ?", (_now_iso(), user_id))


def delete_user(user_id: int) -> bool:
    """注销账号：删除该账号的记录、分析、设置与账号本身。

    研究库中的复核样本是评估记录，不随个人账号删除，只解除复核人关联。
    """
    if not user_by_id(user_id):
        return False
    execute("DELETE FROM entries WHERE user_id = ?", (user_id,))
    execute("DELETE FROM analyses WHERE user_id = ?", (user_id,))
    execute("DELETE FROM settings WHERE user_id = ?", (user_id,))
    execute("DELETE FROM users WHERE id = ?", (user_id,))
    execute(
        "UPDATE review_cases SET reviewer_id = NULL, reviewer = reviewer || '（已注销）' WHERE reviewer_id = ?",
        (user_id,),
        path=RESEARCH_DB,
    )
    return True


# --------------------------------------------------------------------------
# 个人端数据
# --------------------------------------------------------------------------

def settings(user_id: int) -> dict:
    rows = query("SELECT key, value FROM settings WHERE user_id = ?", (user_id,))
    merged = dict(DEFAULT_SETTINGS)
    merged.update({row["key"]: row["value"] for row in rows})
    return merged


def save_settings(user_id: int, updates: dict) -> dict:
    for key, value in updates.items():
        if key in DEFAULT_SETTINGS:
            execute(
                "INSERT INTO settings (user_id, key, value) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value",
                (user_id, key, value),
            )
    return settings(user_id)


def personal_stats(user_id: int) -> dict:
    scope = (user_id,)
    return {
        "entries": query_one("SELECT COUNT(*) AS c FROM entries WHERE user_id = ?", scope)["c"],
        "analyses": query_one("SELECT COUNT(*) AS c FROM analyses WHERE user_id = ?", scope)["c"],
        "days": query_one("SELECT COUNT(DISTINCT day) AS c FROM entries WHERE user_id = ?", scope)["c"],
        "last_entry": (
            query_one(
                "SELECT created_at FROM entries WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
                scope,
            )
            or {}
        ).get("created_at"),
    }
