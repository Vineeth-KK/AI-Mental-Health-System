# tests/test_phase1_privacy.py
"""Comprehensive tests for CareAI 2.0 Phase 1: Privacy, Consent & Data Control Centre.
Uses strictly isolated in-memory / tmp_path SQLite databases and synthetic users.
"""

import os
import sys
import json
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from extensions import db
from models.user import User
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.chat import ChatMessage
from models.alert import SafetyAlert
from models.case_note import CaseSummary
from models.privacy import UserConsent, ConsentHistory, AuditLog, RetentionPolicy
from services.privacy import (
    get_user_consents,
    has_consent,
    set_user_consent,
    set_counselor_scope,
    can_counselor_access_patient,
)
from services.db_migration import run_additive_migrations


class Phase1TestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SECRET_KEY = "phase1-isolated-test-secret"


@pytest.fixture
def app():
    app = create_app(Phase1TestConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def users(app):
    with app.app_context():
        u1 = User(username="alice_p1", email="alice_p1@test.com", role="user")
        u1.set_password("AlicePass123!")
        u2 = User(username="bob_p1", email="bob_p1@test.com", role="user")
        u2.set_password("BobPass123!")
        c1 = User(username="counselor_p1", email="counselor_p1@test.com", role="counselor")
        c1.set_password("CounselorPass123!")
        c2 = User(username="counselor2_p1", email="counselor2_p1@test.com", role="counselor")
        c2.set_password("CounselorPass123!")
        db.session.add_all([u1, u2, c1, c2])
        db.session.commit()
        return {"u1": u1.id, "u2": u2.id, "c1": c1.id, "c2": c2.id}


def _login(client, email, password):
    return client.post("/login", data={"email": email, "password": password})


def test_default_consents_disabled_and_future_unavailable(app, users):
    with app.app_context():
        consents = get_user_consents(users["u1"])
        assert len(consents) == 8
        assert all(c["granted"] is False for c in consents)
        future_scopes = {c["scope"]: c for c in consents if not c["available_now"]}
        # Phase 3 enabled ai_memory (still default False); voice_audio_retention remains unavailable until Phase 6
        assert "voice_audio_retention" in future_scopes
        with pytest.raises(ValueError, match="unavailable"):
            set_user_consent(users["u1"], "voice_audio_retention", True)


def test_consent_grant_withdraw_and_history(client, app, users):
    _login(client, "alice_p1@test.com", "AlicePass123!")
    r1 = client.post("/api/privacy/consents", json={"scope": "counselor_access", "granted": True})
    assert r1.status_code == 200
    assert r1.get_json()["consent"]["granted"] is True

    r2 = client.post("/api/privacy/consents", json={"scope": "counselor_access", "granted": False})
    assert r2.status_code == 200
    assert r2.get_json()["consent"]["granted"] is False
    assert r2.get_json()["consent"]["withdrawn_at"] is not None

    with app.app_context():
        assert has_consent(users["u1"], "counselor_access") is False
        hist = ConsentHistory.query.filter_by(user_id=users["u1"], scope="counselor_access").order_by(ConsentHistory.id.asc()).all()
        assert [h.action for h in hist] == ["granted", "withdrawn"]


def test_privacy_centre_page_and_isolation(client, app, users):
    with app.app_context():
        db.session.add(JournalEntry(user_id=users["u1"], content="ALICE_SECRET_JOURNAL"))
        db.session.add(JournalEntry(user_id=users["u2"], content="BOB_SECRET_JOURNAL"))
        db.session.commit()

    _login(client, "alice_p1@test.com", "AlicePass123!")
    r = client.get("/privacy")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "Privacy &amp; Data Controls" in html
    assert "ALICE_SECRET_JOURNAL" in html
    assert "BOB_SECRET_JOURNAL" not in html


def test_personal_data_export_and_reauth(client, app, users):
    with app.app_context():
        db.session.add(CheckIn(user_id=users["u1"], mood=7, anxiety=3, stress=4, sleep_quality=8, isolation_score=2, distress_score=0.26, distress_level="low"))
        db.session.add(JournalEntry(user_id=users["u1"], content="My private reflection"))
        db.session.add(ChatMessage(user_id=users["u1"], role="user", content="Hello CareAI"))
        db.session.add(JournalEntry(user_id=users["u2"], content="OTHER_USER_PRIVATE_ENTRY"))
        db.session.commit()

    _login(client, "alice_p1@test.com", "AlicePass123!")

    # Wrong password rejected (403) + audit logged
    bad = client.post("/api/privacy/export", json={"password": "WrongPassword!"})
    assert bad.status_code == 403

    # Valid re-authentication returns JSON bundle without sensitive credentials
    ok = client.post("/api/privacy/export", json={"password": "AlicePass123!"})
    assert ok.status_code == 200
    payload = json.loads(ok.get_data(as_text=True))
    assert payload["profile"]["email"] == "alice_p1@test.com"
    assert "password_hash" not in payload["profile"]
    assert len(payload["checkins"]) == 1
    assert len(payload["journals"]) == 1
    assert len(payload["chat_messages"]) == 1
    raw_dump = json.dumps(payload)
    assert "OTHER_USER_PRIVATE_ENTRY" not in raw_dump
    assert "scrypt:" not in raw_dump
    assert "pbkdf2:" not in raw_dump

    with app.app_context():
        exp_logs = AuditLog.query.filter_by(subject_id=users["u1"], action="data_export").all()
        assert len(exp_logs) == 1
        assert "My private reflection" not in (exp_logs[0].details or "")


def test_selective_journal_chat_deletion_and_derived_cleanup(client, app, users):
    with app.app_context():
        j1 = JournalEntry(user_id=users["u1"], content="Journal one to delete")
        j2 = JournalEntry(user_id=users["u1"], content="Journal two to keep")
        j_bob = JournalEntry(user_id=users["u2"], content="Bob journal")
        m1 = ChatMessage(user_id=users["u1"], role="user", content="Chat one delete")
        m2 = ChatMessage(user_id=users["u1"], role="assistant", content="Chat two keep")
        m_bob = ChatMessage(user_id=users["u2"], role="user", content="Bob chat")
        alert = SafetyAlert(user_id=users["u1"], message="Critical alert preserved", risk_level="critical")
        draft = CaseSummary(user_id=users["u1"], full_content="Draft referencing journal", status="draft")
        db.session.add_all([j1, j2, j_bob, m1, m2, m_bob, alert, draft])
        db.session.commit()
        ids = {"j1": j1.id, "j2": j2.id, "j_bob": j_bob.id, "m1": m1.id, "m2": m2.id, "m_bob": m_bob.id, "alert": alert.id, "draft": draft.id}

    _login(client, "alice_p1@test.com", "AlicePass123!")

    # Unauthorized deletions blocked (403)
    assert client.delete(f"/api/privacy/journals/{ids['j_bob']}").status_code == 403
    assert client.delete("/api/privacy/chat/messages", json={"message_ids": [ids["m_bob"]]}).status_code == 403

    # Selective journal delete
    rj = client.delete(f"/api/privacy/journals/{ids['j1']}")
    assert rj.status_code == 200

    # Selective chat delete
    rc = client.delete("/api/privacy/chat/messages", json={"message_ids": [ids["m1"]]})
    assert rc.status_code == 200
    assert rc.get_json()["deleted_count"] == 1

    with app.app_context():
        assert db.session.get(JournalEntry, ids["j1"]) is None
        assert db.session.get(JournalEntry, ids["j2"]) is not None
        assert db.session.get(JournalEntry, ids["j_bob"]) is not None
        assert db.session.get(ChatMessage, ids["m1"]) is None
        assert db.session.get(ChatMessage, ids["m2"]) is not None
        assert db.session.get(ChatMessage, ids["m_bob"]) is not None
        # SafetyAlert must NOT be silently deleted
        assert db.session.get(SafetyAlert, ids["alert"]) is not None
        # Unapproved draft CaseSummary invalidated
        updated_draft = db.session.get(CaseSummary, ids["draft"])
        assert updated_draft.status == "source_deleted"


def test_counselor_consent_enforcement_withdrawal_and_audit(client, app, users):
    with app.app_context():
        db.session.add(JournalEntry(user_id=users["u1"], content="PRIVATE_JOURNAL_CONTENT_XYZ"))
        db.session.add(SafetyAlert(user_id=users["u1"], message="Urgent risk indicator", risk_level="critical"))
        db.session.commit()

    # 1. Without consent, counselor cannot access patient detail, narrative, or case summary
    _login(client, "counselor_p1@test.com", "CounselorPass123!")
    assert client.get(f"/counselor/patient/{users['u1']}").status_code == 403
    assert client.post(f"/api/counselor/case-summary/generate/{users['u1']}").status_code == 403
    assert client.post(f"/api/counselor/narrative/{users['u1']}").status_code == 403

    # Counselor dashboard still renders safety triage queue while withholding routine metrics
    dash = client.get("/counselor/dashboard")
    assert dash.status_code == 200
    assert "Withheld" in dash.get_data(as_text=True)

    # 2. Patient grants consent -> counselor can access, and access is logged
    with app.app_context():
        set_user_consent(users["u1"], "counselor_access", True)
        set_counselor_scope(users["u1"], users["c1"])

    assert client.get(f"/counselor/patient/{users['u1']}").status_code == 200
    assert client.post(f"/api/counselor/narrative/{users['u1']}").status_code == 200

    # Counselor 2 is outside explicit CounselorAccessScope -> blocked (403)
    client.get("/logout")
    _login(client, "counselor2_p1@test.com", "CounselorPass123!")
    assert client.get(f"/counselor/patient/{users['u1']}").status_code == 403

    # 3. Patient withdraws consent -> Counselor 1 is immediately blocked again
    with app.app_context():
        set_user_consent(users["u1"], "counselor_access", False)

    client.get("/logout")
    _login(client, "counselor_p1@test.com", "CounselorPass123!")
    assert client.get(f"/counselor/patient/{users['u1']}").status_code == 403

    # 4. Audit logs record granted & denied accesses without leaking raw journal text
    with app.app_context():
        logs = AuditLog.query.filter_by(subject_id=users["u1"]).all()
        actions = {l.action for l in logs}
        assert "counselor_access_denied" in actions
        assert "counselor_view_patient" in actions
        assert "counselor_generate_narrative" in actions
        for l in logs:
            assert "PRIVATE_JOURNAL_CONTENT_XYZ" not in (l.details or "")


def test_csrf_protection_on_privacy_endpoints(tmp_path):
    class CsrfConfig(Config):
        TESTING = True
        WTF_CSRF_ENABLED = True
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp_path / 'csrf.db').as_posix()}"
        SECRET_KEY = "csrf-phase1-secret"

    csrf_app = create_app(CsrfConfig)
    with csrf_app.app_context():
        u = User(username="csrf_u", email="csrf@test.com", role="user")
        u.set_password("Pass123!")
        db.session.add(u)
        db.session.commit()

    c = csrf_app.test_client()
    # Login without CSRF fails 400; test POST to /api/privacy/consents without CSRF
    with c.session_transaction() as sess:
        sess["_user_id"] = "1"
        sess["_fresh"] = True
    r = c.post("/api/privacy/consents", json={"scope": "counselor_access", "granted": True})
    assert r.status_code == 400


def test_additive_migration_preserves_existing_records_and_env_separation(tmp_path):
    db_file = tmp_path / "mig_p1.db"

    class MigConfig(Config):
        TESTING = True
        WTF_CSRF_ENABLED = False
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_file.as_posix()}"

    app1 = create_app(MigConfig)
    with app1.app_context():
        u = User(username="keep_me", email="keep@test.com", role="user")
        u.set_password("Pass123!")
        db.session.add(u)
        db.session.commit()
        run_additive_migrations(app1)
        assert User.query.filter_by(email="keep@test.com").count() == 1
        assert db.session.query(RetentionPolicy).count() == 0

    # Verify separate environment config intact
    assert Config.OLLAMA_MODEL == "llama3.2"
    assert Config.GROQ_MODEL == "openai/gpt-oss-120b"
