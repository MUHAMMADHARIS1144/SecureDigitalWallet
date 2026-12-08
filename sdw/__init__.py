"""SecureDigitalWallet - photo protection and deepfake detection (CS426 A3)."""
from __future__ import annotations

import secrets
from datetime import datetime, timezone

from flask import Flask, abort, g, jsonify, render_template, request, session

from sdw import db as dbmod
from sdw.config import FlaskConfig

__version__ = "1.0.0"


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates",
                static_folder="static")
    app.config.from_object(FlaskConfig)
    if test_config:
        app.config.update(test_config)

    dbmod.register_app(app)
    conn = dbmod.connect(app.config["DATABASE"])
    try:
        dbmod.init_db(conn)
        # A scan that was RUNNING when the server stopped can never finish.
        conn.execute(
            """UPDATE scans SET status='FAILED', finished_at=?,
                 error_message='Interrupted by a server restart.'
               WHERE status IN ('QUEUED','RUNNING')""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),))
        conn.commit()
    finally:
        conn.close()

    # ------------------------------------------------------------ CSRF
    def csrf_token() -> str:
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_urlsafe(32)
        return session["_csrf"]

    @app.before_request
    def _csrf_protect():
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            sent = (request.form.get("csrf_token")
                    or request.headers.get("X-CSRF-Token", ""))
            expected = session.get("_csrf", "")
            if not expected or not secrets.compare_digest(sent, expected):
                abort(400, description="Missing or invalid CSRF token. "
                                       "Reload the page and try again.")

    @app.context_processor
    def _inject():
        return {"csrf_token": csrf_token, "app_version": __version__,
                "now_year": datetime.now().year}

    # ------------------------------------------------------ headers
    @app.after_request
    def _headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; form-action 'self'; frame-ancestors 'none'; "
            "base-uri 'self'")
        if request.endpoint and request.endpoint not in {"static"}:
            resp.headers.setdefault("Cache-Control", "private, no-store")
        return resp

    # --------------------------------------------------- blueprints
    from sdw.auth import bp as auth_bp
    from sdw.views import bp as main_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)

    # ------------------------------------------------------ errors
    def _wants_json() -> bool:
        return (request.path.endswith("/progress")
                or request.accept_mimetypes.best == "application/json")

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(500)
    def _error(err):
        code = getattr(err, "code", 500)
        desc = getattr(err, "description", "Something went wrong.")
        if code == 413:
            desc = "That file is too large."
        if _wants_json():
            return jsonify({"error": desc, "status": code}), code
        return render_template("error.html", code=code, message=desc), code

    return app
