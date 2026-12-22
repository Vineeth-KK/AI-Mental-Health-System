# extensions.py
"""Initialize Flask extensions used across the app."""

from flask import request, jsonify, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager
from flask_wtf import CSRFProtect

# SQLAlchemy instance (will be linked to app in app factory)
db = SQLAlchemy()

# Login manager for user session handling
login_manager = LoginManager()
login_manager.login_view = "auth.login"


@login_manager.unauthorized_handler
def unauthorized():
    if request.path.startswith("/api/") or request.is_json:
        return jsonify({"error": "Authentication required."}), 401
    return redirect(url_for("auth.login", next=request.url))


# CSRF protection for forms and API endpoints
csrf = CSRFProtect()
