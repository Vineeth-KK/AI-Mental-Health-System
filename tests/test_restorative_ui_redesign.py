# tests/test_restorative_ui_redesign.py
"""Tests for the CareAI 2.0 Editorial UI/UX Transformation."""

import os
from app import create_app
from config import Config
from extensions import db
from models.user import User


class EditorialUIConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SECRET_KEY = "editorial-ui-isolated-secret"


def test_landing_page_and_webp_assets_and_palette():
    app = create_app(EditorialUIConfig)
    with app.app_context():
        db.create_all()
        client = app.test_client()

        # Public landing page at /
        res = client.get("/")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "Quiet your mind. Find clarity." in html
        assert "Instrument+Serif" in html
        assert "hero-mountain-lake.webp" in html
        assert "hero-forest-sunlight.webp" in html
        assert "closing-dawn-sky.webp" in html
        assert "Academic AI-powered wellbeing support prototype" in html
        assert "988" in html and "14416" in html

        # CSS tokens check (and verify #FFFFFF never appears in CSS)
        css_res = client.get("/static/css/style.css")
        assert css_res.status_code == 200
        css = css_res.get_data(as_text=True)
        assert "#FFFFFF" not in css.upper()
        for token in ["#0D1330", "#07070A", "#05070F", "#202023", "#F8F6F3", "#0E0F12"]:
            assert token in css

        # WebP files exist on disk and are served
        for fname in [
            "hero-forest-sunlight.webp",
            "hero-mountain-lake.webp",
            "reflection-interior.webp",
            "breathing-meadow.webp",
            "closing-dawn-sky.webp",
        ]:
            assert os.path.exists(os.path.join("static", "img", fname))
            assert client.get(f"/static/img/{fname}").status_code == 200

        # Authenticated user on / still redirects to /dashboard
        u = User(username="ed_user", email="ed_user@example.com", role="user")
        u.set_password("password123")
        db.session.add(u)
        db.session.commit()
        client.post("/login", data={"email": "ed_user@example.com", "password": "password123"})
        r_auth_root = client.get("/", follow_redirects=False)
        assert r_auth_root.status_code == 302
        assert "/dashboard" in r_auth_root.headers.get("Location", "")

        db.session.remove()
        db.drop_all()
