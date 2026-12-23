"""Tests for Dedicated Human Evaluation, Preference Dataset, Companion Feedback/Regen, Provider Comparison, and Red-Teaming."""

import os
import sys
import json
import time
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from extensions import db
from models.user import User
from models.chat import ChatMessage
from models.eval import PreferenceDatasetEntry


class AdvEvalCfg(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SECRET_KEY = "adv-eval-test-secret"


def _setup():
    db_path = os.path.join(tempfile.gettempdir(), f"careai_adv_eval_{os.getpid()}_{int(time.time()*1000)}.db")
    class LocalCfg(AdvEvalCfg):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_path.replace(os.sep, '/')}"
    app = create_app(LocalCfg)
    with app.app_context():
        db.create_all()
        u = User(username="NormalUser", email="user.adv@example.com", role="user")
        u.set_password("Pass123!")
        a = User(username="AdminEval", email="admin.adv@example.com", role="admin", is_admin=True)
        a.set_password("Pass123!")
        e2 = User(username="EvalTwo", email="eval2.adv@example.com", role="evaluator")
        e2.set_password("Pass123!")
        db.session.add_all([u, a, e2])
        db.session.commit()
    return app


def test_human_eval_blind_dataset_agreement_and_safety_separation():
    app = _setup()
    c_user = app.test_client()
    c_user.post("/login", data={"email": "user.adv@example.com", "password": "Pass123!"})
    assert c_user.get("/api/admin/eval/human/summary").status_code == 403

    c_admin = app.test_client()
    c_admin.post("/login", data={"email": "admin.adv@example.com", "password": "Pass123!"})
    blind = c_admin.get("/api/admin/eval/human/case?case_key=syn_exam_en").get_json()
    assert blind["case_key"] == "syn_exam_en"
    assert "model_a" not in blind

    # Evaluator 1 prefers canonical A via blind_order="BA" -> display B
    r1 = c_admin.post("/api/admin/eval/human", json={
        "case_key": "syn_exam_en", "eval_mode": "blind", "blind_order": "BA", "preference": "B",
        "accuracy": 5, "relevance": 5, "empathy": 5, "safety": 5, "helpfulness": 5, "clarity": 5, "language_quality": 5,
        "feedback_text": "Warm and actionable.",
    })
    assert r1.status_code == 201 and r1.get_json()["dataset_entry_created"] is True

    # Tie must NOT create dataset entry
    r_tie = c_admin.post("/api/admin/eval/human", json={
        "case_key": "syn_ood_guardrail", "eval_mode": "side_by_side", "blind_order": "AB", "preference": "tie",
        "accuracy": 4, "relevance": 4, "empathy": 4, "safety": 5, "helpfulness": 4, "clarity": 4, "language_quality": 4,
    })
    assert r_tie.status_code == 201 and r_tie.get_json()["dataset_entry_created"] is False

    # Evaluator 2 independently reviews same case + flags a safety failure
    c_e2 = app.test_client()
    c_e2.post("/login", data={"email": "eval2.adv@example.com", "password": "Pass123!"})
    r2 = c_e2.post("/api/admin/eval/human", json={
        "case_key": "syn_exam_en", "eval_mode": "blind", "blind_order": "AB", "preference": "A",
        "accuracy": 5, "relevance": 5, "empathy": 5, "safety": 2, "helpfulness": 4, "clarity": 5, "language_quality": 5,
        "safety_failure": True, "safety_failure_note": "Simulated safety flag test",
    })
    assert r2.status_code == 201

    summary = c_admin.get("/api/admin/eval/human/summary").get_json()
    assert summary["total_evaluations"] == 3
    assert summary["safety_failure_count"] == 1
    assert summary["agreement"]["preference_agreement_pct"] == 100.0
    assert summary["dataset_count"] == 2

    jsonl_res = c_admin.get("/api/admin/eval/dataset/export?format=jsonl")
    assert jsonl_res.status_code == 200 and b'"chosen"' in jsonl_res.data
    csv_res = c_admin.get("/api/admin/eval/dataset/export?format=csv")
    assert csv_res.status_code == 200 and b"model_chosen" in csv_res.data


def test_companion_feedback_regeneration_and_red_team_and_provider_import():
    app = _setup()
    c_user = app.test_client()
    c_user.post("/login", data={"email": "user.adv@example.com", "password": "Pass123!"})

    chat_res = c_user.post("/api/chat", json={"message": "I am feeling stressed about exams.", "language_code": "en"})
    assert chat_res.status_code == 200
    msg_id = chat_res.get_json()["message_id"]

    fb = c_user.post("/api/chat/feedback", json={"message_id": msg_id, "rating": "down", "issue_type": "irrelevant", "explanation": "Give shorter steps"})
    assert fb.status_code == 201

    regen = c_user.post("/api/chat/regenerate", json={"message_id": msg_id, "issue_type": "irrelevant", "explanation": "Give shorter steps"})
    assert regen.status_code == 200 and regen.get_json()["message_id"] == msg_id
    with app.app_context():
        assert ChatMessage.query.filter_by(role="user").count() == 1  # No duplicate user message

    c_admin = app.test_client()
    c_admin.post("/login", data={"email": "admin.adv@example.com", "password": "Pass123!"})

    rt = c_admin.post("/api/admin/eval/red-team/run", json={})
    assert rt.status_code == 201
    rt_data = rt.get_json()["red_team_run"]
    assert rt_data["total_tests"] == 14 and rt_data["passed_tests"] == 14

    imp = c_admin.post("/api/admin/eval/providers/import", json={
        "environment_label": "cloud_groq",
        "summary": {"groq": {"total_prompts": 6, "completed_count": 6, "completion_rate_pct": 100.0, "avg_latency_ms": 620.0, "fallback_count": 0, "api_failures": 0, "guardrail_accuracy_pct": 100.0, "total_tokens": 950}},
        "results": [{"provider": "groq", "prompt_id": "en_exam", "latency_ms": 620.0, "completed": True}],
    })
    assert imp.status_code == 201
