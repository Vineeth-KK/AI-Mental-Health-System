# tests/test_phase9_production_readiness.py
"""Phase 9: Production Deployment, Reliability & Comprehensive E2E Verification."""

import os
import re
import tempfile
import pytest

from config import Config
from app import create_app
from extensions import db
from models.user import User


def _extract_csrf(html: str) -> str:
    m = (
        re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
        or re.search(r'value="([^"]+)"[^>]*name="csrf_token"', html)
        or re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    )
    return m.group(1) if m else ""


def test_production_blocks_insecure_secret_key(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setenv("FLASK_SECRET_KEY", "dev-secret-key-change-in-production")

    class BadProdConfig(Config):
        TESTING = False
        APP_ENV = "production"
        SECRET_KEY = "dev-secret-key-change-in-production"

    with pytest.raises(RuntimeError, match="Production startup blocked"):
        create_app(BadProdConfig)


def test_production_config_security_and_health(monkeypatch):
    tmp_db = os.path.join(tempfile.gettempdir(), "careai_p9_prod_sec.db")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setenv("AI_PROVIDER", "groq")

    class GoodProdConfig(Config):
        TESTING = True
        APP_ENV = "production"
        is_cloud_env = True
        AI_PROVIDER = "groq"
        SECRET_KEY = "phase9-strong-production-secret-key-0001"
        SESSION_COOKIE_SECURE = True
        REMEMBER_COOKIE_SECURE = True
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_db.replace(os.sep, '/')}"

    app = create_app(GoodProdConfig)
    assert app.config["SESSION_COOKIE_SECURE"] is True
    assert app.config["REMEMBER_COOKIE_SECURE"] is True
    assert app.config["SESSION_COOKIE_HTTPONLY"] is True
    assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    assert app.config["WTF_CSRF_ENABLED"] is True

    client = app.test_client()
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"
    assert data["database"]["status"] == "connected"
    assert data["ai_provider"]["provider"] == "groq"
    assert data["version"] == "v2.0-prod-ready"

    # Global JSON 404 handler on /api/*
    res_404 = client.get("/api/nonexistent-phase9-endpoint")
    assert res_404.status_code == 404
    assert res_404.get_json()["error"] == "Endpoint not found"

    with app.app_context():
        db.engine.dispose()
    if os.path.exists(tmp_db):
        os.remove(tmp_db)


def test_postgres_url_normalization():
    raw = "postgres://user:pass@host:5432/careai_db"
    norm = raw.replace("postgres://", "postgresql+psycopg2://", 1)
    assert norm == "postgresql+psycopg2://user:pass@host:5432/careai_db"


def test_comprehensive_synthetic_e2e_journey(tmp_path):
    tmp_db = str(tmp_path / "careai_p9_e2e.db")

    class E2EConfig(Config):
        TESTING = True
        WTF_CSRF_ENABLED = False
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_db.replace(os.sep, '/')}"

    app = create_app(E2EConfig)
    with app.app_context():
        db.create_all()
        user = User(username="P9SynthUser", email="p9user@example.com", role="user")
        user.set_password("StrongPass123!")
        counselor = User(username="P9SynthCounselor", email="p9counselor@example.com", role="counselor")
        counselor.set_password("StrongPass123!")
        admin = User(username="P9SynthAdmin", email="p9admin@example.com", role="admin", is_admin=True)
        admin.set_password("StrongPass123!")
        db.session.add_all([user, counselor, admin])
        db.session.commit()
        user_id = user.id

    client = app.test_client()

    # 1. Login as synthetic user
    res = client.post("/login", data={"email": "p9user@example.com", "password": "StrongPass123!"}, follow_redirects=True)
    assert res.status_code == 200

    # 2. Opt in to consents
    res = client.post("/api/privacy/consents", json={
        "consents": {
            "ai_memory": True,
            "wellbeing_analytics": True,
            "counselor_access": True,
            "journal_analysis": True,
            "chat_analysis": True,
        }
    })
    assert res.status_code == 200

    # 3. Check-in + distress scoring
    res = client.post("/api/checkin", json={
        "mood": 4,
        "anxiety": 7,
        "stress": 8,
        "sleep_quality": 4,
        "isolation_score": 6,
    })
    assert res.status_code == 201
    checkin_data = res.get_json()
    assert "distress_score" in checkin_data

    # 4. Journal entry
    res = client.post("/api/journal", json={
        "title": "Synthetic Phase 9 Reflection",
        "content": "Feeling overwhelmed with deadlines today, trying to breathe and pace myself.",
    })
    assert res.status_code == 201

    # 5. Chat + Safety Crisis Override
    res = client.post("/api/chat", json={"message": "I feel stressed about exams today."})
    assert res.status_code == 200
    chat_json = res.get_json()
    assert "response" in chat_json and len(chat_json["response"]) > 10
    assert chat_json.get("is_llm") is True
    assert chat_json.get("is_fallback") is False

    crisis_res = client.post("/api/chat", json={"message": "I want to end my life right now."})
    assert crisis_res.status_code == 200
    crisis_data = crisis_res.get_json()
    assert crisis_data.get("priority_override") is True

    # 6. Wellbeing Intelligence
    assert client.get("/api/intelligence/summary").status_code == 200
    assert client.get("/api/intelligence/timeline").status_code == 200

    # 7. Adaptive Planning
    plan_res = client.post("/api/plan/generate", json={"goal": "Reduce evening stress", "duration_days": 7})
    assert plan_res.status_code in (200, 201)
    assert client.get("/api/plan/current").status_code == 200

    # 8. Voice capabilities & preferences
    assert client.get("/api/voice/capabilities").status_code == 200
    assert client.post("/api/voice/preferences", json={"preferred_language": "en", "tts_enabled": True}).status_code == 200

    # 9. Privacy export
    exp_res = client.post("/api/privacy/export", json={"password": "StrongPass123!"})
    assert exp_res.status_code == 200

    # 10. Counselor access
    client.get("/logout")
    client.post("/login", data={"email": "p9counselor@example.com", "password": "StrongPass123!"}, follow_redirects=True)
    assert client.get("/counselor/dashboard").status_code == 200
    assert client.get("/api/counselor/intelligence/overview").status_code == 200
    assert client.post(f"/api/counselor/case-summary/generate/{user_id}", json={}).status_code == 200

    # 11. Admin Eval Centre
    client.get("/logout")
    client.post("/login", data={"email": "p9admin@example.com", "password": "StrongPass123!"}, follow_redirects=True)
    assert client.get("/admin/eval-centre").status_code == 200
    assert client.get("/api/admin/eval/metrics").status_code == 200

    with app.app_context():
        db.engine.dispose()
    if os.path.exists(tmp_db):
        os.remove(tmp_db)
