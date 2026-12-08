"""Registration, login and session handling."""
from __future__ import annotations

import functools
import sqlite3
import time
from datetime import datetime, timezone

from flask import (Blueprint, flash, g, redirect, render_template, request,
                   session, url_for)

from sdw import audit
from sdw.db import get_db
from sdw.security import (ValidationError, hash_password, validate_password_strength,
                          validate_username, verify_password)

bp = Blueprint("auth", __name__)

#: (username_lower, ip) -> (failures, first_failure_monotonic)
_FAILS: dict[tuple[str, str], tuple[int, float]] = {}
_MAX_FAILS = 5
_LOCK_SECONDS = 300

# A real scrypt hash of a throwaway string, verified against when the username
# does not exist so that "unknown user" and "wrong password" take equally long
# and cannot be told apart by timing.
_DUMMY_HASH = hash_password("timing-equaliser-not-a-real-password")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _locked(key: tuple[str, str]) -> int:
    """Seconds of lockout remaining, or 0."""
    rec = _FAILS.get(key)
    if not rec:
        return 0
    count, first = rec
    elapsed = time.monotonic() - first
    if elapsed > _LOCK_SECONDS:
        _FAILS.pop(key, None)
        return 0
    return int(_LOCK_SECONDS - elapsed) if count >= _MAX_FAILS else 0


def _record_fail(key: tuple[str, str]) -> None:
    count, first = _FAILS.get(key, (0, time.monotonic()))
    _FAILS[key] = (count + 1, first)


@bp.before_app_request
def _load_user():
    uid = session.get("user_id")
    g.user = None
    if uid is not None:
        row = get_db().execute(
            "SELECT id, username, email, created_at FROM users "
            "WHERE id = ? AND is_active = 1", (uid,)).fetchone()
        if row is None:
            session.clear()
        g.user = row


def login_required(view):
    @functools.wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("auth.login", next=request.path))
        return view(*a, **kw)
    return wrapped


def _safe_next(target: str | None) -> str:
    """Only allow same-site relative redirects (blocks open redirects)."""
    if target and target.startswith("/") and not target.startswith("//") \
            and "\\" not in target:
        return target
    return url_for("views.dashboard")


@bp.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("views.dashboard"))
    if request.method == "POST":
        db = get_db()
        try:
            username = validate_username(request.form.get("username", ""))
            password = request.form.get("password", "")
            if password != request.form.get("confirm", ""):
                raise ValidationError("The two passwords do not match.")
            validate_password_strength(password)
            email = (request.form.get("email", "").strip() or None)
            if email and ("@" not in email or len(email) > 254):
                raise ValidationError("That email address does not look valid.")
            try:
                cur = db.execute(
                    "INSERT INTO users (username, email, password_hash, "
                    "created_at) VALUES (?,?,?,?)",
                    (username, email, hash_password(password), _now()))
            except sqlite3.IntegrityError:
                raise ValidationError("That username is already taken.")
            db.commit()
            audit.append_record(db, actor=username, action="USER_REGISTERED",
                                subject=f"user:{cur.lastrowid}",
                                payload={"username": username})
            flash("Account created. Please sign in.", "success")
            return redirect(url_for("auth.login"))
        except ValidationError as exc:
            flash(str(exc), "error")
    return render_template("register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("views.dashboard"))
    if request.method == "POST":
        db = get_db()
        username = request.form.get("username", "").strip()
        key = (username.lower(), request.remote_addr or "?")
        wait = _locked(key)
        if wait:
            flash(f"Too many failed attempts. Try again in {wait} seconds.",
                  "error")
            return render_template("login.html"), 429
        row = db.execute("SELECT * FROM users WHERE username = ? AND "
                         "is_active = 1", (username,)).fetchone()
        ok = verify_password(row["password_hash"] if row else _DUMMY_HASH,
                             request.form.get("password", ""))
        if row is not None and ok:
            _FAILS.pop(key, None)
            session.clear()                      # prevents session fixation
            session["user_id"] = row["id"]
            session.permanent = True
            db.execute("UPDATE users SET last_login_at=? WHERE id=?",
                       (_now(), row["id"]))
            db.commit()
            audit.append_record(db, actor=row["username"], action="LOGIN_SUCCESS",
                                subject=f"user:{row['id']}")
            return redirect(_safe_next(request.args.get("next")))
        _record_fail(key)
        audit.append_record(db, actor=username[:32] or "unknown",
                            action="LOGIN_FAILED", subject="auth",
                            payload={"remote": request.remote_addr})
        flash("Incorrect username or password.", "error")
    return render_template("login.html")


@bp.route("/logout", methods=["POST"])
def logout():
    if g.user:
        audit.append_record(get_db(), actor=g.user["username"],
                            action="LOGOUT", subject=f"user:{g.user['id']}")
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
