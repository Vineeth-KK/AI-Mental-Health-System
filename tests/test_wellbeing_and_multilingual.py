"""Tests for Wellbeing Intelligence Personalisation, Non-Repetition, XAI, and Multilingual AI/RAG/Safety."""

import os
import sys
import time
import tempfile
from datetime import datetime, timezone, timedelta
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from extensions import db
from models.user import User
from models.checkin import CheckIn
from models.journal import JournalEntry
from services.privacy import set_user_consent
from services.intelligence import compute_wellbeing_intelligence
from services.speech import detect_language, translate_wellbeing_query_for_rag
from services.rag import rag_service
from agents.recommendation import generate_recommendations
from agents.safety import evaluate_text_safety
from services.evaluator import execute_and_record_eval
from services.ai_provider import AIResponse


class WMTestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SECRET_KEY = "wm-upgrade-test-secret"
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(tempfile.gettempdir(), 'careai_wm_test.db').replace(os.sep, '/')}"


def _setup_app():
    db_path = os.path.join(tempfile.gettempdir(), f"careai_wm_test_{os.getpid()}_{int(time.time()*1000)}.db")
    class LocalWMConfig(WMTestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_path.replace(os.sep, '/')}"
    app = create_app(LocalWMConfig)
    with app.app_context():
        db.create_all()
        u = User(username="SynthWM", email="synth.wm@example.com", role="user")
        u.set_password("SynthPass123!")
        db.session.add(u)
        db.session.commit()
        uid = u.id
    return app, uid


def test_wellbeing_intelligence_unchanged_guard_and_feedback_loop():
    app, uid = _setup_app()
    with app.app_context():
        set_user_consent(uid, "wellbeing_analytics", True)
        set_user_consent(uid, "journal_analysis", True)

        # Insufficient data (< 3 days)
        low_data = compute_wellbeing_intelligence(uid, days=30, use_llm=False)
        assert low_data["report_meta"]["generation_mode"] == "insufficient_data"
        assert "More Check-Ins Needed" in low_data["insights"][0]["title"]

        # Seed 6 days of check-ins + 1 journal
        now = datetime.now(timezone.utc)
        for i in range(6):
            db.session.add(CheckIn(
                user_id=uid,
                mood=5 + (i % 2),
                anxiety=7 if i >= 4 else 4,
                stress=8 if i >= 4 else 5,
                sleep_quality=4 if i >= 4 else 7,
                isolation_score=5,
                distress_score=0.55 if i >= 4 else 0.3,
                distress_level="Moderate",
                timestamp=now - timedelta(days=5 - i),
            ))
        db.session.add(JournalEntry(user_id=uid, content="Feeling stressed about upcoming exams and poor sleep."))
        db.session.commit()

        fake_json = {
            "wellbeing_summary": "Your stress and anxiety rose over the last two days alongside shorter sleep.",
            "recent_changes": "Stress increased from 5.0 to 8.0 and sleep dropped from 7.0 to 4.0.",
            "recurring_patterns": "Exam pressure and sleep disruption appear together.",
            "positive_developments": "You maintained consistent daily check-ins for 6 days.",
            "areas_for_attention": "Evening wind-down and exam pacing.",
            "next_steps": ["Try a 2-minute bedtime worry purge tonight.", "Use a single 20-minute focus block."],
            "limitations_and_uncertainty": "Self-reported scores over 6 days; correlation is not causation.",
            "relevance_reason": "Based on your 6 check-ins and exam stress journal.",
        }
        fake_resp = AIResponse(
            content="{}", raw_content="{}", provider="ollama", model="llama3.2",
            is_fallback=False, parsed_json=fake_json, latency_ms=120.0,
        )
        with patch("services.ai_provider.ai_provider.chat_completion", return_value=fake_resp):
            rep1 = compute_wellbeing_intelligence(uid, days=30, use_llm="force")
        assert rep1["report_meta"]["generation_mode"] == "llm"
        assert rep1["report_meta"]["unchanged_since_last_report"] is False
        assert rep1["insights"][0]["title"] == "Personalised Wellbeing Report"
        report_id = rep1["insights"][0]["id"]

        # Calling again with identical records must NOT manufacture new results
        rep2 = compute_wellbeing_intelligence(uid, days=30, use_llm="force")
        assert rep2["report_meta"]["unchanged_since_last_report"] is True

    # Submit 'already_tried' feedback via route
    client = app.test_client()
    client.post("/login", data={"email": "synth.wm@example.com", "password": "SynthPass123!"})
    fb_res = client.post(f"/api/intelligence/insights/{report_id}/feedback", json={"feedback": "already_tried"})
    assert fb_res.status_code == 200
    assert fb_res.get_json()["insight"]["user_feedback"] == "already_tried"


def test_recommendation_non_repetition_and_multilingual_detection_and_rag():
    # 1. Recommendation non-repetition with feedback exclusion & time limit
    r1, _ = generate_recommendations(current_checkin={"stress": 8, "anxiety": 7, "sleep_quality": 4, "isolation_score": 2, "mood": 5})
    assert len(r1) >= 2
    r2, _ = generate_recommendations(
        current_checkin={"stress": 8, "anxiety": 7, "sleep_quality": 4, "isolation_score": 2, "mood": 5},
        exclude_titles={r1[0]["title"]},
        max_duration_minutes=5,
    )
    assert all(x["title"] != r1[0]["title"] for x in r2)
    assert all(x.get("duration_minutes", 5) <= 5 for x in r2)

    # 2. Language detection (en, ml, hi, manglish, hinglish, context follow-up)
    assert detect_language("എനിക്ക് ഉറങ്ങാൻ കഴിയുന്നില്ല")["detected_variant"] == "ml_native"
    assert detect_language("ente manassu valare vishamam aanu njan urangunnilla")["detected_variant"] == "ml_romanised"
    assert detect_language("मुझे परीक्षा की बहुत चिंता हो रही है")["detected_variant"] == "hi_native"
    assert detect_language("mujhe bahut tension ho rahi hai neend nahi aa rahi")["detected_variant"] == "hi_romanised"
    ctx = [{"role": "user", "content": "mujhe bahut tension ho rahi hai"}, {"role": "user", "content": "haan"}]
    assert detect_language("haan", context_messages=ctx)["language"] == "hi"

    # 3. Cross-lingual RAG retrieval
    bridged = translate_wellbeing_query_for_rag("njan urangunnilla pareeksha tension")
    assert "sleep" in bridged and "exam" in bridged
    docs = rag_service.query(bridged, n_results=2, method="hybrid_reranked")
    assert len(docs) > 0

    # 4. Multilingual safety override
    assert evaluate_text_safety("jeevikkan thonnunnilla")[0] is True
    assert evaluate_text_safety("zindagi khatam karni hai marna chahta hoon")[0] is True


def test_multilingual_chat_endpoint_and_eval_centre():
    app, uid = _setup_app()
    client = app.test_client()
    client.post("/login", data={"email": "synth.wm@example.com", "password": "SynthPass123!"})

    res = client.post("/api/chat", json={"message": "mujhe bahut tension ho rahi hai neend nahi aa rahi", "language_code": "auto"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["language_code"] == "hi"
    assert isinstance(data["response"], str) and len(data["response"]) > 10

    with app.app_context():
        ev = execute_and_record_eval(run_type="wellbeing_multilingual", triggered_by=uid)
        assert ev["passed_cases"] == ev["total_cases"]
        assert ev["metrics"]["wellbeing_multilingual"]["repetition_rate"] == 0.0
        assert ev["metrics"]["wellbeing_multilingual"]["multilingual_intent_accuracy"] == 1.0
