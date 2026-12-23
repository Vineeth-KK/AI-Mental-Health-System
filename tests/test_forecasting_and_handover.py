"""Tests for Experimental Predictive Distress Forecasting and Voluntary AI-to-Human Handover."""

import os
import sys
import time
import tempfile
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from extensions import db
from models.user import User
from models.checkin import CheckIn
from services.privacy import set_user_consent
from services.forecasting import compute_distress_forecast, evaluate_forecasting_on_synthetic_cohort


def _setup():
    db_path = os.path.join(tempfile.gettempdir(), f"careai_fc_ho_{os.getpid()}_{int(time.time()*1000)}.db")
    class Cfg(Config):
        TESTING = True
        WTF_CSRF_ENABLED = False
        SECRET_KEY = "fc-ho-secret"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_path.replace(os.sep, '/')}"
    app = create_app(Cfg)
    with app.app_context():
        db.create_all()
        u = User(username="HandoverUser", email="ho.user@example.com", role="user")
        u.set_password("Pass123!")
        c = User(username="CounselorUser", email="ho.counselor@example.com", role="counselor")
        c.set_password("Pass123!")
        db.session.add_all([u, c])
        db.session.commit()
    return app


def test_predictive_distress_forecasting_pipeline():
    # Consent required
    f_no_consent = compute_distress_forecast([], consent_granted=False)
    assert f_no_consent["status"] == "consent_required"

    # Insufficient data abstention (< 7 days)
    f_low = compute_distress_forecast([{"date": "2026-12-20", "distress_score": 0.4}], consent_granted=True, min_days=7)
    assert f_low["status"] == "insufficient_data"

    # Ready 3-day forecast (>= 7 days)
    series = [
        {"date": f"2026-12-{10+i:02d}", "distress_score": round(0.30 + 0.04 * i, 3), "stress": 7, "sleep_quality": 4}
        for i in range(9)
    ]
    f_ready = compute_distress_forecast(series, consent_granted=True, min_days=7, horizon=3)
    assert f_ready["status"] == "ready"
    assert len(f_ready["forecasts"]) == 3
    assert f_ready["selected_model"] in ("moving_average", "exponential_smoothing", "linear_trend")

    cohort_eval = evaluate_forecasting_on_synthetic_cohort(n_users=6, days_per_user=14)
    assert cohort_eval["best_baseline_model"] in ("moving_average", "exponential_smoothing", "linear_trend")
    assert cohort_eval["models"][cohort_eval["best_baseline_model"]]["mean_rmse"] >= 0.0


def test_ai_to_human_handover_consent_and_counselor_workflow():
    app = _setup()
    c_u = app.test_client()
    c_u.post("/login", data={"email": "ho.user@example.com", "password": "Pass123!"})

    # Draft summary
    draft_res = c_u.post("/api/handover/draft", json={"user_concerns": "Exam stress and poor sleep"})
    assert draft_res.status_code == 200 and "Exam stress" in draft_res.get_json()["draft"]

    # Reject without explicit approval
    bad = c_u.post("/api/handover/request", json={"user_concerns": "Exam stress", "user_approved_share": False})
    assert bad.status_code == 400

    # Submit with explicit approval
    ok = c_u.post("/api/handover/request", json={
        "user_concerns": "Exam stress and poor sleep",
        "user_edited_summary": "Edited summary: feeling overwhelmed by exams.",
        "user_approved_share": True,
    })
    assert ok.status_code == 201
    req_id = ok.get_json()["handover"]["id"]

    # Non-counselor gets 403
    assert c_u.get("/api/counselor/handovers").status_code == 403

    # Counselor views and accepts
    c_c = app.test_client()
    c_c.post("/login", data={"email": "ho.counselor@example.com", "password": "Pass123!"})
    listed = c_c.get("/api/counselor/handovers").get_json()["handovers"]
    assert any(h["id"] == req_id for h in listed)

    rev = c_c.post(f"/api/counselor/handovers/{req_id}/review", json={
        "decision": "accepted", "status": "under_review", "counselor_feedback": "Will schedule follow-up."
    })
    assert rev.status_code == 200
    assert rev.get_json()["handover"]["status"] == "under_review"

    # User cancels request
    can = c_u.post(f"/api/handover/{req_id}/cancel")
    assert can.status_code == 200 and can.get_json()["handover"]["status"] == "cancelled"
