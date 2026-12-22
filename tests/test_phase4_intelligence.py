# tests/test_phase4_intelligence.py
"""Comprehensive isolated tests for CareAI 2.0 Phase 4:
- Personal Wellbeing Intelligence (7d/30d, weekly/monthly comparisons, missing days, multi-entry days)
- Personal Baseline & Conservative Anomaly Detection (MAD / robust z-score, constant values, <5 days)
- Smart Emotional Pattern Detection (unified timeline, theme extraction, confirm/reject/edit, Pearson/Spearman)
- Explainable AI ('Why This Insight?', evidence separation, non-diagnostic framing, feedback)
- Privacy, Consent Enforcement, Cross-User Isolation, and Derived Data Invalidation
- Phase 4 Evaluation & 50-Query RAG Benchmark
"""

import os
import sys
from datetime import datetime, timezone, timedelta
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from extensions import db
from models.user import User
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.chat import ChatMessage
from models.intelligence import ConfirmedTheme, WellbeingInsight
from services.privacy import set_user_consent, delete_user_journal
from services.intelligence import (
    aggregate_daily_checkins,
    compute_personal_baseline,
    detect_baseline_anomalies,
    compute_associations,
    compute_wellbeing_intelligence,
    build_unified_timeline,
)
from services.evaluator import (
    SYNTHETIC_RAG_BENCHMARK,
    run_rag_evaluation,
    run_phase4_intelligence_evaluation,
    execute_and_record_eval,
)


class Phase4TestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SECRET_KEY = "phase4-isolated-test-secret"


@pytest.fixture
def app():
    app = create_app(Phase4TestConfig)
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def _create_user(username, role="user"):
    u = User(username=username, email=f"{username}@example.com", role=role)
    u.set_password("StrongPass123!")
    db.session.add(u)
    db.session.commit()
    return u


def _login(client, username, password="StrongPass123!"):
    return client.post("/login", data={"email": f"{username}@example.com", "password": password}, follow_redirects=False)


def _seed_checkins(user_id, rows):
    now = datetime.now(timezone.utc)
    for days_ago, mood, stress, anxiety, sleep, iso, distress in rows:
        c = CheckIn(
            user_id=user_id,
            mood=mood,
            stress=stress,
            anxiety=anxiety,
            sleep_quality=sleep,
            isolation_score=iso,
            distress_score=distress,
            timestamp=now - timedelta(days=days_ago),
        )
        db.session.add(c)
    db.session.commit()


# ---------------------------------------------------------------------------
# 1-5: Statistical Engine & Edge-Case Scenarios
# ---------------------------------------------------------------------------

def test_zero_and_single_checkin_insufficient_history(app):
    u = _create_user("p4_empty")
    set_user_consent(u.id, "wellbeing_analytics", True)

    res0 = compute_wellbeing_intelligence(u.id, days=30)
    assert res0["baseline"]["status"] == "insufficient_data"
    assert res0["analytics"]["days_observed"] == 0
    assert res0["insights"][0]["explanation"]["evidence_sufficiency"] == "insufficient_evidence"

    _seed_checkins(u.id, [(0, 6, 4, 4, 7, 3, 0.35)])
    res1 = compute_wellbeing_intelligence(u.id, days=30)
    assert res1["baseline"]["status"] == "insufficient_data"
    assert res1["analytics"]["days_observed"] == 1


def test_multiple_daily_entries_and_missing_days_not_zero_filled(app):
    base = datetime(2026, 2, 1, 9, 0, tzinfo=timezone.utc)
    raw = [
        {"timestamp": base, "mood": 4, "stress": 8, "anxiety": 6, "sleep_quality": 5, "isolation_score": 4, "distress_score": 0.6},
        {"timestamp": base + timedelta(hours=6), "mood": 8, "stress": 4, "anxiety": 4, "sleep_quality": 7, "isolation_score": 2, "distress_score": 0.4},
        # Day 2 missing intentionally
        {"timestamp": base + timedelta(days=2), "mood": 7, "stress": 3, "anxiety": 3, "sleep_quality": 8, "isolation_score": 2, "distress_score": 0.25},
    ]
    daily = aggregate_daily_checkins(raw)
    assert len(daily) == 2
    assert daily[0]["entries_count"] == 2
    assert daily[0]["mood"] == 6.0
    assert daily[0]["stress"] == 6.0


def test_improving_mood_increasing_stress_and_stable_trends(app):
    u = _create_user("p4_trends")
    set_user_consent(u.id, "wellbeing_analytics", True)
    # Previous 7 days (days 13..7 ago): low mood (4), low stress (3), stable sleep (7)
    # Recent 7 days (days 6..0 ago): higher mood (8), higher stress (8), stable sleep (7)
    rows = []
    for d in range(13, 6, -1):
        rows.append((d, 4, 3, 4, 7, 3, 0.4))
    for d in range(6, -1, -1):
        rows.append((d, 8, 8, 4, 7, 3, 0.55))
    _seed_checkins(u.id, rows)

    res = compute_wellbeing_intelligence(u.id, days=30)
    assert res["baseline"]["status"] == "ready"
    wc = res["analytics"]["weekly_comparison"]
    assert wc["mood"]["delta"] == pytest.approx(4.0, abs=0.1)
    assert wc["stress"]["delta"] == pytest.approx(5.0, abs=0.1)
    assert wc["sleep_quality"]["delta"] == pytest.approx(0.0, abs=0.1)


def test_constant_values_and_outlier_anomaly_detection(app):
    const_daily = [
        {"date": f"2026-01-{i+1:02d}", "mood": 6.0, "stress": 4.0, "anxiety": 4.0, "sleep_quality": 7.0, "isolation_score": 3.0, "distress_score": 0.3}
        for i in range(7)
    ]
    b_const = compute_personal_baseline(const_daily, min_days=5)
    assert b_const["status"] == "ready"
    assert b_const["metrics"]["mood"]["stdev"] == 0.0
    assert detect_baseline_anomalies(b_const) == []

    # Outlier on latest day
    outlier_daily = const_daily[:-1] + [
        {"date": "2026-01-07", "mood": 1.0, "stress": 10.0, "anxiety": 9.0, "sleep_quality": 2.0, "isolation_score": 8.0, "distress_score": 0.9}
    ]
    b_out = compute_personal_baseline(outlier_daily, min_days=5)
    anoms = detect_baseline_anomalies(b_out, z_threshold=2.0)
    assert len(anoms) >= 1
    assert any(a["indicator"] == "stress" for a in anoms)
    assert all("personal median" in a["observation"].lower() for a in anoms)


def test_sleep_stress_statistical_association_non_causal(app):
    daily = [
        {"date": f"2026-01-{i+1:02d}", "mood": 5 + (i % 3), "stress": 9 - i, "anxiety": 5.0, "sleep_quality": 2 + i, "isolation_score": 3.0, "distress_score": 0.5}
        for i in range(7)
    ]
    assoc = compute_associations(daily, min_days=5)
    pair = [a for a in assoc if {a["indicator_a"], a["indicator_b"]} == {"sleep_quality", "stress"}]
    assert len(pair) == 1
    assert pair[0]["pearson_r"] < -0.9
    assert pair[0]["spearman_rho"] < -0.9
    assert "does not imply causation" in pair[0]["note"].lower()


# ---------------------------------------------------------------------------
# 6-10: Themes, Explainability, Consent, Invalidation, Cross-User Isolation
# ---------------------------------------------------------------------------

def test_consent_gating_for_analytics_journal_and_chat(app):
    u = _create_user("p4_consent")
    _seed_checkins(u.id, [(d, 6, 5, 5, 6, 3, 0.4) for d in range(6)])
    db.session.add(JournalEntry(user_id=u.id, content="Exam deadlines and coursework stress keep me up."))
    db.session.add(ChatMessage(user_id=u.id, role="user", content="I feel lonely and disconnected from friends.", distress_score=0.5))
    db.session.commit()

    # Without wellbeing_analytics consent -> anomalies & associations gated off
    res_no = compute_wellbeing_intelligence(u.id, days=30)
    assert res_no["consents"]["wellbeing_analytics"] is False
    assert res_no["associations"] == []
    assert res_no["anomalies"] == []
    assert res_no["themes"] == []

    # With wellbeing_analytics ONLY (no journal_analysis / chat_analysis)
    set_user_consent(u.id, "wellbeing_analytics", True)
    res_partial = compute_wellbeing_intelligence(u.id, days=30)
    assert res_partial["consents"]["wellbeing_analytics"] is True
    assert res_partial["consents"]["journal_analysis"] is False
    assert res_partial["themes"] == []

    # Grant journal_analysis -> extracts academic_pressure theme
    set_user_consent(u.id, "journal_analysis", True)
    res_j = compute_wellbeing_intelligence(u.id, days=30)
    assert any(t["theme_key"] == "academic_pressure" for t in res_j["themes"])

    # Withdraw wellbeing_analytics -> invalidates stored insights
    assert WellbeingInsight.query.filter_by(user_id=u.id, invalidated_at=None).count() >= 1
    set_user_consent(u.id, "wellbeing_analytics", False)
    assert WellbeingInsight.query.filter_by(user_id=u.id, invalidated_at=None).count() == 0


def test_source_deletion_invalidates_derived_insights_and_timeline(app):
    u = _create_user("p4_delete")
    set_user_consent(u.id, "wellbeing_analytics", True)
    set_user_consent(u.id, "journal_analysis", True)
    _seed_checkins(u.id, [(d, 6, 5, 5, 6, 3, 0.4) for d in range(6)])
    j = JournalEntry(user_id=u.id, content="Insomnia and late night screen time ruined my sleep routine.")
    db.session.add(j)
    db.session.commit()

    compute_wellbeing_intelligence(u.id, days=30)
    assert WellbeingInsight.query.filter_by(user_id=u.id).count() >= 1
    tl = build_unified_timeline(u.id, days=30, source_filter="journal")
    assert len(tl) == 1

    ok, _ = delete_user_journal(u.id, j.id)
    assert ok is True
    assert WellbeingInsight.query.filter_by(user_id=u.id, invalidated_at=None).count() == 0
    assert build_unified_timeline(u.id, days=30, source_filter="journal") == []


def test_theme_confirm_reject_feedback_and_cross_user_isolation(app, client):
    u1 = _create_user("p4_u1")
    u2 = _create_user("p4_u2")
    set_user_consent(u1.id, "wellbeing_analytics", True)
    set_user_consent(u1.id, "journal_analysis", True)
    _seed_checkins(u1.id, [(d, 6, 5, 5, 6, 3, 0.4) for d in range(6)])
    db.session.add(JournalEntry(user_id=u1.id, content="Work overload and burnout at the office."))
    db.session.commit()

    res = compute_wellbeing_intelligence(u1.id, days=30)
    theme_id = res["themes"][0]["id"]
    insight_id = res["insights"][0]["id"]

    # u2 tries to modify u1's theme or insight -> 403
    _login(client, "p4_u2")
    r_cross_t = client.post(f"/api/intelligence/themes/{theme_id}", json={"action": "confirm"})
    assert r_cross_t.status_code == 403
    r_cross_i = client.post(f"/api/intelligence/insights/{insight_id}/feedback", json={"feedback": "useful"})
    assert r_cross_i.status_code == 403

    # u1 edits/confirms theme and marks insight useful
    client.get("/logout")
    _login(client, "p4_u1")
    r_ok_t = client.post(f"/api/intelligence/themes/{theme_id}", json={"action": "edit", "theme_label": "Office Workload"})
    assert r_ok_t.status_code == 200
    assert r_ok_t.get_json()["theme"]["status"] == "confirmed"
    assert r_ok_t.get_json()["theme"]["theme_label"] == "Office Workload"

    r_ok_i = client.post(f"/api/intelligence/insights/{insight_id}/feedback", json={"feedback": "useful"})
    assert r_ok_i.status_code == 200
    assert r_ok_i.get_json()["insight"]["user_feedback"] == "useful"


def test_intelligence_routes_and_non_diagnostic_explainability(app, client):
    u = _create_user("p4_ui")
    set_user_consent(u.id, "wellbeing_analytics", True)
    _seed_checkins(u.id, [(d, 7 - (d % 2), 4 + (d % 3), 4, 7, 2, 0.35) for d in range(8)])

    _login(client, "p4_ui")
    page = client.get("/intelligence")
    assert page.status_code == 200
    assert b"Personal Wellbeing Intelligence" in page.data

    api_sum = client.get("/api/intelligence/summary?days=30")
    assert api_sum.status_code == 200
    data = api_sum.get_json()
    assert data["baseline"]["status"] == "ready"
    assert len(data["insights"]) >= 1
    first_ins = data["insights"][0]
    assert "explanation" in first_ins
    assert "calculation_method" in first_ins["explanation"]
    assert "limitations" in first_ins["explanation"]
    assert "diagnosis" not in first_ins["summary"].lower()


# ---------------------------------------------------------------------------
# 11-12: Expanded 50-Query RAG Benchmark & Phase 4 Eval Centre Integration
# ---------------------------------------------------------------------------

def test_expanded_50_query_rag_and_phase4_eval_suite(app):
    assert len(SYNTHETIC_RAG_BENCHMARK) == 50
    rag_res = run_rag_evaluation(k=3)
    assert rag_res["dataset_size"] == 50
    assert rag_res["methods"]["keyword"]["evidence_queries"] == 40
    assert rag_res["methods"]["keyword"]["no_evidence_queries"] == 10

    p4_res = run_phase4_intelligence_evaluation()
    assert p4_res["total_cases"] == 6
    assert p4_res["passed_cases"] == 6

    admin = _create_user("p4_admin", role="admin")
    rec = execute_and_record_eval(run_type="phase4", triggered_by=admin.id)
    assert rec["run_type"] == "phase4"
    assert rec["passed_cases"] == rec["total_cases"] == 6
