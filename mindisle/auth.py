"""本地账号：注册、登录、退出，以及页面与接口的登录 / 角色守卫。"""

from __future__ import annotations

import re

from flask import Blueprint, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from . import db

bp = Blueprint("auth", __name__)

USERNAME_RE = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fa5]{2,20}$")


def hash_password(password: str) -> str:
    return generate_password_hash(password, method="pbkdf2:sha256")


def load_user() -> dict | None:
    user_id = session.get("user_id")
    if not user_id:
        return None
    return db.user_by_id(user_id)


def _wants_json() -> bool:
    return "/api/" in request.path


def require_user():
    """个人端：未登录跳登录页，接口返回 401。"""
    user = load_user()
    if user is None:
        if _wants_json():
            return jsonify({"ok": False, "message": "请先登录"}), 401
        return redirect(url_for("auth.login", next=request.path))
    g.user = user
    return None


def _safe_next(value: str | None) -> str:
    if value and value.startswith("/") and not value.startswith("//"):
        return value
    return url_for("personal.index")


def _login(user: dict) -> None:
    session.clear()
    session["user_id"] = user["id"]
    session.permanent = True
    db.set_last_login(user["id"])


@bp.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id") and request.method == "GET":
        return redirect(url_for("personal.index"))

    next_url = request.values.get("next") or url_for("personal.index")
    notice = "账号已注销，该账号的记录与分析已从本机删除。" if request.args.get("deleted") else None
    if request.method == "GET":
        return render_template("login.html", next=next_url, username="", error=None, notice=notice)

    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""
    user = db.find_user(username)
    if not user or not check_password_hash(user["password_hash"], password):
        return (
            render_template("login.html", next=next_url, username=username, error="用户名或密码不正确", notice=None),
            400,
        )
    _login(user)
    return redirect(_safe_next(next_url))


@bp.get("/demo")
def demo_login():
    """一键进入演示：直接以 demo 账号登录，免去每次手动输入账号密码。"""
    user = db.find_user(db.DEMO_USERNAME)
    if user is None:
        return redirect(url_for("auth.login"))
    _login(user)
    return redirect(url_for("personal.index"))


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html", username="", display_name="", error=None)

    username = (request.form.get("username") or "").strip()
    display_name = (request.form.get("display_name") or "").strip() or username
    password = request.form.get("password") or ""
    confirm = request.form.get("confirm") or ""

    def fail(message: str):
        return (
            render_template(
                "register.html",
                username=username,
                display_name=display_name,
                error=message,
            ),
            400,
        )

    if not USERNAME_RE.match(username):
        return fail("用户名需为 2–20 位中文、字母、数字或下划线")
    if len(display_name) > 20:
        return fail("昵称最多 20 个字")
    if len(password) < 6:
        return fail("密码至少 6 位")
    if password != confirm:
        return fail("两次输入的密码不一致")
    if db.find_user(username):
        return fail("这个用户名已经被注册")

    user_id = db.create_user(username, hash_password(password), display_name)
    _login(db.user_by_id(user_id))
    return redirect(url_for("personal.index"))


@bp.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
