import os
import pytest
from app import create_app
from config import Config
from extensions import db
from models.user import User


class Phase8UIConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SECRET_KEY = "phase8-ui-isolated-secret"


@pytest.fixture
def phase8_client():
    app = create_app(Phase8UIConfig)

    with app.app_context():
        db.create_all()
        user = User(username="ui_user", email="ui_user@example.com", role="user")
        user.set_password("password123")
        counselor = User(username="ui_counselor", email="ui_counselor@example.com", role="counselor")
        counselor.set_password("password123")
        admin = User(username="ui_admin", email="ui_admin@example.com", role="admin")
        admin.set_password("password123")
        db.session.add_all([user, counselor, admin])
        db.session.commit()

        client = app.test_client()
        yield client, app
        db.session.remove()
        db.drop_all()


def _login(client, email, password="password123"):
    return client.post("/login", data={"email": email, "password": password}, follow_redirects=True)


def test_phase8_auth_pages_and_theme_assets(phase8_client):
    client, _ = phase8_client
    r_login = client.get("/login")
    assert r_login.status_code == 200
    html = r_login.get_data(as_text=True)
    assert 'id="fillDemoBtn"' in html
    assert 'id="toggleLoginPw"' in html
    assert 'static/js/theme.js' in html
    assert 'careai-theme' in html
    assert '988' in html and '14416' in html

    r_reg = client.get("/register")
    assert r_reg.status_code == 200
    assert 'id="registerForm"' in r_reg.get_data(as_text=True)


def test_phase8_user_pages_preserve_contracts_and_hide_restricted_nav(phase8_client):
    client, _ = phase8_client
    _login(client, "ui_user@example.com")

    # Dashboard
    dash = client.get("/dashboard").get_data(as_text=True)
    for marker in ["metricsChart", "distressChart", "careSidebar", "careMobileDrawer", "data-theme-toggle"]:
        assert marker in dash
    assert "/counselor/dashboard" not in dash
    assert "/admin/eval-centre" not in dash

    # Chat & Voice
    chat = client.get("/chat").get_data(as_text=True)
    for marker in [
        "chatForm", "chatInput", "chatMessages", "sendBtn", "micBtn",
        "micStopBtn", "micCancelBtn", "voiceLangSelect", "ttsSpeakBtn",
        "agentActivityBody", "clearChatBtn"
    ]:
        assert marker in chat

    # Check-in
    checkin = client.get("/checkin").get_data(as_text=True)
    for marker in [
        "checkinForm", "mood", "anxiety", "stress", "sleep_quality",
        "isolation_score", "previewScore", "previewBadge", "submitCheckinBtn"
    ]:
        assert marker in checkin

    # Journal
    journal = client.get("/journal").get_data(as_text=True)
    for marker in ["journalForm", "journalContent", "saveJournalBtn", "journalResultCard", "previousReflectionsList"]:
        assert marker in journal

    # Intelligence
    intel = client.get("/intelligence").get_data(as_text=True)
    for marker in ["intelDaysSelect", "timelineSourceFilter", "timelineContainer"]:
        assert marker in intel

    # Plan
    plan = client.get("/plan").get_data(as_text=True)
    for marker in ["planGenForm", "planGoal", "planPeriod", "planMaxMin"]:
        assert marker in plan

    # Privacy
    privacy = client.get("/privacy").get_data(as_text=True)
    for marker in [
        "privacyAlertBox", "retentionForm", "exportForm", "exportPassword",
        "addMemoryForm", "clearMemoriesBtn", "clearAllChatsBtn"
    ]:
        assert marker in privacy


def test_phase8_counselor_and_admin_portals_render_and_enforce_roles(phase8_client):
    client, _ = phase8_client

    # User cannot access counselor or admin pages
    _login(client, "ui_user@example.com")
    assert client.get("/counselor/dashboard").status_code in (302, 401, 403)
    assert client.get("/admin/eval-centre").status_code in (302, 401, 403)

    # Counselor portal
    client.get("/logout")
    _login(client, "ui_counselor@example.com")
    c_html = client.get("/counselor/dashboard").get_data(as_text=True)
    for marker in ["alertFilterSelect", "patientSearchInput", "alertModal", "saveAlertStatusBtn"]:
        assert marker in c_html

    # Admin eval centre
    client.get("/logout")
    _login(client, "ui_admin@example.com")
    a_html = client.get("/admin/eval-centre").get_data(as_text=True)
    for marker in ["windowSelect", "runEvalBtn", "latestEvalBox", "evalAlertBox"]:
        assert marker in a_html
