"""MindIsle 应用包：Flask 工厂、蓝图注册与会话配置。

启动入口在仓库根目录的 app.py：
  python app.py                 # http://127.0.0.1:5000
  python app.py --seed-demo     # 先写入几条演示记录
"""

from __future__ import annotations

import secrets
from datetime import timedelta

from flask import Flask, g

from . import db
from .auth import bp as auth_bp
from .web.lab import bp as lab_bp
from .web.personal import bp as personal_bp


def _secret_key() -> str:
    """会话签名密钥：首次启动生成并保存到 instance/，重启后登录状态仍有效。"""
    path = db.INSTANCE_DIR / "secret_key"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    key = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key, encoding="utf-8")
    return key


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config.update(
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        SECRET_KEY=_secret_key(),
        PERMANENT_SESSION_LIFETIME=timedelta(days=14),
        TEMPLATES_AUTO_RELOAD=True,
        SEND_FILE_MAX_AGE_DEFAULT=0,
    )
    app.json.ensure_ascii = False

    db.init()

    app.register_blueprint(auth_bp)
    app.register_blueprint(personal_bp)
    app.register_blueprint(lab_bp)

    @app.after_request
    def _no_stale_html(response):
        """页面不缓存：改完模板或样式刷新即可看到新版本，不会被旧页面挡住。"""
        if response.mimetype == "text/html":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.context_processor
    def _inject_user():
        return {"current_user": g.get("user")}

    return app
