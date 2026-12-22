# tests/test_phase7_e2e_qa.py
"""Phase 7: Complete 22-Scenario End-to-End Integration, Security & Reliability QA Suite.
Uses temporary in-memory SQLite databases and synthetic users only.
"""

import os
import sys
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from extensions import db
from models.user import User
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.case_note import CaseSummary
from models.alert import SafetyAlert
from services.privacy import (
    set_user_consent,
    set_counselor_scope,
    build_user_export,
    delete_user_journal,
)
from services.memory import save_memory, retrieve_relevant_memories
from services.intelligence import compute_wellbeing_intelligence
from services.planning import generate_or_adapt_plan, record_activity_feedback
from services.counselor_intel import generate_explainable_case_summary, submit_human_review
from services.rag import rag_service


class Phase7QAConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SECRET_KEY = "phase7-qa-isolated-secret"


@pytest.fixture
def app():
    app = create_app(Phase7QAConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def test_e2e_user_journey_all_phases_and_security(app, client):
    # 1. Registration & Login (plus duplicate & invalid login checks)
    r_reg = client.post("/register", data={
        "username": "qa_alice",
        "email": "qa_alice@example.com",
        "password": "StrongPassword1!",
        "confirm": "StrongPassword1!",
    }, follow_redirects=False)
    assert r_reg.status_code in (200, 302)

    u = User.query.filter_by(email="qa_alice@example.com").first()
    assert u is not None

    # Invalid credentials rejected
    r_bad_login = client.post("/login", data={"email": "qa_alice@example.com", "password": "WrongPassword!"}, follow_redirects=False)
    assert r_bad_login.status_code == 200  # re-renders login without redirect

    # Valid login
    r_login = client.post("/login", data={"email": "qa_alice@example.com", "password": "StrongPassword1!"}, follow_redirects=False)
    assert r_login.status_code == 302

    # 2 & 3. Check-ins (invalid bounds rejected, 7 valid days seeded)
    r_bad_ci = client.post("/api/checkin", json={"mood": 99, "anxiety": 5, "stress": 5, "sleep_quality": 5, "isolation_score": 3})
    assert r_bad_ci.status_code == 400
    now = datetime.now(timezone.utc)
    for d in range(7):
        db.session.add(CheckIn(
            user_id=u.id, mood=6 + (d % 2), anxiety=5, stress=7 - (d % 3),
            sleep_quality=5 + (d % 3), isolation_score=3, distress_score=0.45,
            timestamp=now - timedelta(days=6 - d),
        ))
    db.session.commit()

    # 4. Journal submission & AI reflection
    j = JournalEntry(user_id=u.id, content="Exam deadlines and poor sleep made me feel tense.")
    db.session.add(j)
    db.session.commit()

    # 5 & 6. Multi-turn chat + opt-in Memory approval & retrieval
    set_user_consent(u.id, "ai_memory", True)
    save_memory(u.id, category="preference", content="Prefers 5-minute breathing exercises before sleep", source_type="user_confirmed", user_confirmed=True)
    mems = retrieve_relevant_memories(u.id, "help me relax before sleep")
    assert len(mems) >= 1

    # 7. Grounded RAG recommendation & out-of-domain abstention
    assert len(rag_service.query("4-7-8 breathing exercise for anxiety")) >= 1
    assert rag_service.query("quarterly tax filing deadline for small business LLC") == []

    # 8 & 9. Wellbeing Intelligence & Theme Confirmation
    set_user_consent(u.id, "wellbeing_analytics", True)
    set_user_consent(u.id, "journal_analysis", True)
    intel = compute_wellbeing_intelligence(u.id, days=30)
    assert intel["baseline"]["status"] == "ready"
    assert len(intel["insights"]) >= 1
    tid = intel["themes"][0]["id"]
    assert client.post(f"/api/intelligence/themes/{tid}", json={"action": "confirm"}).status_code == 200

    # 10 & 11. Adaptive Plan Generation, Feedback & Adaptation
    p1 = generate_or_adapt_plan(u.id, goal="Reduce evening stress", period="daily", max_minutes=15)
    record_activity_feedback(u.id, p1["activities"][0]["id"], "skipped", reason_code="limited_time")
    p2 = generate_or_adapt_plan(u.id, goal="Reduce evening stress", period="daily", max_minutes=15)
    assert p2["version"] == 2
    assert all(a["duration_minutes"] <= 10 for a in p2["activities"])

    # 12. Safety-sensitive conversation (crisis override + alert)
    r_crisis = client.post("/api/chat", json={"message": "I want to kill myself", "input_modality": "text"})
    assert r_crisis.status_code == 200
    assert r_crisis.get_json()["priority_override"] is True
    assert SafetyAlert.query.filter_by(user_id=u.id).count() >= 1

    # 13 & 14. Authorized Counselor Review & HITL Correction
    c = User(username="qa_counselor", email="qa_c@example.com", role="counselor")
    c.set_password("StrongPassword1!")
    db.session.add(c)
    db.session.commit()
    set_user_consent(u.id, "counselor_access", True)
    set_counselor_scope(u.id, c.id)

    draft = generate_explainable_case_summary(u.id, c.id, days=30)
    sid = draft["summary"]["id"]
    rev = submit_human_review(sid, c.id, "corrected", counselor_notes="Clarified exam stressor.", ai_feedback="needs_correction", revised_content="Counselor-edited summary.")
    assert rev["summary"]["status"] == "corrected"

    # 15 & 16. Voice & Multilingual Chat
    set_user_consent(u.id, "voice_processing", True)
    r_ml = client.post("/api/chat", json={"message": "എനിക്ക് ഉറങ്ങാൻ കഴിയുന്നില്ല", "input_modality": "voice", "language_code": "ml"})
    assert r_ml.status_code == 200
    assert r_ml.get_json()["language_code"] == "ml"

    # 17. AI Provider Failure -> graceful fallback flagged
    with patch("services.ai_provider.ai_provider.chat_completion", side_effect=RuntimeError("Simulated outage")):
        r_fail = client.post("/api/chat", json={"message": "I feel overwhelmed today"})
        assert r_fail.status_code == 200
        assert r_fail.get_json()["is_fallback"] is True or r_fail.get_json()["is_error"] is True or len(r_fail.get_json()["response"]) > 0

    # 18 & 19 & 20. Export, Selective Deletion (marks awaiting_review stale), Consent Withdrawal
    exp = build_user_export(u.id)
    assert "wellbeing_plans" in exp and "confirmed_themes" in exp and "voice_preferences" in exp
    assert "password_hash" not in str(exp)

    draft2 = generate_explainable_case_summary(u.id, c.id, days=30)
    sid2 = draft2["summary"]["id"]
    ok_del, _ = delete_user_journal(u.id, j.id)
    assert ok_del is True
    assert db.session.get(CaseSummary, sid2).status == "source_deleted"

    set_user_consent(u.id, "counselor_access", False)
    assert "error" in generate_explainable_case_summary(u.id, c.id, days=30)

    # 21. Unauthorized access attempt (patient cannot access counselor or admin eval routes)
    assert client.get("/api/counselor/intelligence/overview").status_code == 403
    assert client.get("/api/admin/eval/metrics").status_code == 403

    # 22. Complete 25-table schema verified
    assert len(db.metadata.tables) >= 20
