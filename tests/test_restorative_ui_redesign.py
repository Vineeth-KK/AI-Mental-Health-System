# tests/test_restorative_ui_redesign.py
"""Tests for the CareAI 2.0 Restorative Intelligence UI/UX Transformation."""

import os
from app import create_app
from config import Config
from extensions import db
from models.user import User


class RestorativeUIConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SECRET_KEY = "restorative-ui-isolated-secret"


def test_landing_page_and_webp_assets_and_palette():
    app = create_app(RestorativeUIConfig)
    with app.app_context():
        db.create_all()
        client = app.test_client()

        # Public landing page at /
        res = client.get("/")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "Restorative intelligence" in html
        assert "DM+Serif+Display" in html
        assert "hero-forest-sunlight.webp" in html
        assert "hero-mountain-lake.webp" in html
        assert "reflection-interior.webp" in html
        assert "academic AI-powered wellbeing support prototype" in html
        assert "988" in html and "14416" in html

        # CSS tokens check
        css_res = client.get("/static/css/style.css")
        assert css_res.status_code == 200
        css = css_res.get_data(as_text=True)
        for token in ["#F7F4EB", "#FFFDF8", "#23483E", "#B8C9B5", "#B46142", "#101B1A", "#192825", "#A8C5AF", "#D49576"]:
            assert token in css

        # WebP files exist on disk and are served
        for fname in [
            "hero-forest-sunlight.webp",
            "hero-mountain-lake.webp",
            "reflection-interior.webp",
            "breathing-meadow.webp",
        ]:
            assert os.path.exists(os.path.join("static", "img", fname))
            assert client.get(f"/static/img/{fname}").status_code == 200

        # Authenticated user on / still redirects to /dashboard
        u = User(username="rest_user", email="rest_user@example.com", role="user")
        u.set_password("password123")
        db.session.add(u)
        db.session.commit()
        client.post("/login", data={"email": "rest_user@example.com", "password": "password123"})
        r_auth_root = client.get("/", follow_redirects=False)
        assert r_auth_root.status_code == 302
        assert "/dashboard" in r_auth_root.headers.get("Location", "")

        db.session.remove()
        db.drop_all()
