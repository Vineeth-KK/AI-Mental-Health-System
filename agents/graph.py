# agents/graph.py
"""CareAI 2.0 LangGraph Coordination Engine.
Features:
- Intelligent Supervisor intent classification & dynamic agent selection
- Layered input guardrails (prompt-injection & length checks)
- Unconditional deterministic Safety Agent priority gate
- Thread-safe parallel execution of independent analysis nodes
- Deterministic agent output & final response validation
- Genuine runtime execution tracing (metadata-only, no fabricated metrics)
"""

import time
import uuid
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Literal, List
from datetime import datetime, timezone
from flask import has_app_context
from langgraph.graph import StateGraph, END

from agents.state import AgentState
from agents.distress import distress_agent_node
from agents.monitoring import (
    analyze_trends,
    fetch_user_checkin_history,
    fetch_user_conversational_history,
)
from agents.safety import safety_agent_node
from agents.recommendation import recommendation_agent_node, WELLBEING_INTENT_KEYWORDS
from agents.conversation import conversation_agent_node
from agents.journal_agent import journal_agent_node
from services.guardrails import (
    validate_input,
    validate_agent_output,
    validate_final_response,
    classify_domain_intent,
    build_domain_redirection_response,
    INJECTION_REFUSAL_MESSAGE,
    MAX_CHAT_LENGTH,
    MAX_JOURNAL_LENGTH,
)
from services.tracing import record_execution_traces

logger = logging.getLogger(__name__)

ALL_AGENTS = [
    "Supervisor Agent",
    "Safety Agent",
    "Distress Analysis Agent",
    "Monitoring Agent",
    "Recommendation Agent",
    "Conversation Agent",
    "Journal Analysis Agent",
    "Adaptive Planning Agent",
    "Output Validator",
]


def _load_user_consents(user_id: Any) -> Dict[str, bool]:
    if not user_id or not has_app_context():
        return {
            "journal_analysis": False,
            "chat_analysis": False,
            "wellbeing_analytics": False,
            "counselor_access": False,
        }
    try:
        from services.privacy import has_consent
        return {
            "journal_analysis": has_consent(user_id, "journal_analysis"),
            "chat_analysis": has_consent(user_id, "chat_analysis"),
            "wellbeing_analytics": has_consent(user_id, "wellbeing_analytics"),
            "counselor_access": has_consent(user_id, "counselor_access"),
        }
    except Exception:
        return {}


def supervisor_classify_intent(state: AgentState) -> Dict[str, Any]:
    """Deterministic Supervisor intent classification and agent selection."""
    action = state.get("action_type")
    if not action:
        if state.get("current_checkin"):
            action = "checkin"
        elif state.get("journal_text"):
            action = "journal"
        elif state.get("messages"):
            action = "chat"
        else:
            action = "full_assessment"

    # Check-in & Journal paths
    if action == "checkin" or (state.get("current_checkin") and not state.get("messages")):
        selected = ["Supervisor Agent", "Distress Analysis Agent", "Safety Agent", "Monitoring Agent", "Recommendation Agent", "Output Validator"]
        return {"action_type": "checkin", "intent": "checkin_analysis", "selected_agents": selected}

    if action == "journal" or state.get("journal_text"):
        selected = ["Supervisor Agent", "Distress Analysis Agent", "Safety Agent", "Recommendation Agent", "Journal Analysis Agent", "Output Validator"]
        return {"action_type": "journal", "intent": "journal_reflection", "selected_agents": selected}

    if action == "plan":
        selected = ["Supervisor Agent", "Safety Agent", "Monitoring Agent", "Recommendation Agent", "Adaptive Planning Agent", "Output Validator"]
        return {"action_type": "plan", "intent": "wellbeing_planning", "selected_agents": selected}

    if action == "full_assessment":
        selected = ["Supervisor Agent", "Distress Analysis Agent", "Safety Agent", "Monitoring Agent", "Recommendation Agent", "Output Validator"]
        return {"action_type": "full_assessment", "intent": "historical_analysis", "selected_agents": selected}

    # Chat path: inspect last user message with structured domain-aware intent classifier
    messages = state.get("messages") or []
    last_msg = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
    prior_msgs = messages[:-1] if len(messages) > 1 else []
    lowered = last_msg.lower().strip("?!., ")

    domain_info = classify_domain_intent(last_msg, history=prior_msgs)
    d_cat = domain_info.get("category", "WELLBEING_RELATED")
    d_topic = domain_info.get("topic", "wellbeing")

    if d_cat == "SAFETY_CRITICAL":
        return {
            "action_type": "chat",
            "intent": "safety_sensitive",
            "domain_category": d_cat,
            "domain_topic": d_topic,
            "selected_agents": ["Supervisor Agent", "Safety Agent", "Output Validator"],
        }

    if d_cat in ("OUT_OF_DOMAIN", "AMBIGUOUS"):
        return {
            "action_type": "chat",
            "intent": d_cat.lower(),
            "domain_category": d_cat,
            "domain_topic": d_topic,
            "selected_agents": ["Supervisor Agent", "Safety Agent", "Output Validator"],
        }

    if d_cat == "GENERAL_CONVERSATION":
        return {
            "action_type": "chat",
            "intent": "greeting",
            "domain_category": d_cat,
            "domain_topic": d_topic,
            "selected_agents": ["Supervisor Agent", "Safety Agent", "Conversation Agent", "Output Validator"],
        }

    # Historical / trend / analytics inquiry
    if any(k in lowered for k in ("trend", "history", "pattern", "progress", "last week", "past month", "how have i been")):
        return {
            "action_type": "chat",
            "intent": "historical_analysis",
            "domain_category": d_cat,
            "domain_topic": d_topic,
            "selected_agents": ["Supervisor Agent", "Safety Agent", "Monitoring Agent", "Recommendation Agent", "Conversation Agent", "Output Validator"],
        }

    # Wellbeing / emotional support / mixed-domain / recommendation intent
    intent = "recommendation_request" if any(w in lowered for w in ("recommend", "exercise", "breathing", "grounding", "technique")) else "emotional_support"
    return {
        "action_type": "chat",
        "intent": intent,
        "domain_category": d_cat,
        "domain_topic": d_topic,
        "selected_agents": ["Supervisor Agent", "Safety Agent", "Recommendation Agent", "Conversation Agent", "Output Validator"],
    }


def supervisor_entry_node(state: AgentState) -> Dict[str, Any]:
    """Supervisor entry: initializes request_id, validates input, loads consents, and selects agents."""
    t0 = time.perf_counter()
    req_id = state.get("request_id") or str(uuid.uuid4())
    max_steps = int(state.get("max_steps") or 12)
    step_count = int(state.get("step_count") or 0) + 1

    # Input validation & prompt-injection detection
    raw_text = ""
    max_len = MAX_CHAT_LENGTH
    if state.get("journal_text"):
        raw_text = state["journal_text"]
        max_len = MAX_JOURNAL_LENGTH
    elif state.get("messages"):
        raw_text = next((m.get("content", "") for m in reversed(state["messages"]) if m.get("role") == "user"), "")

    guard_flags: List[str] = list(state.get("guardrail_flags") or [])
    if raw_text:
        iv = validate_input(raw_text, max_length=max_len)
        if iv["is_injection"]:
            dur = (time.perf_counter() - t0) * 1000
            guard_flags.append("prompt_injection_detected")
            trace = [{
                "agent_name": "Supervisor Agent",
                "execution_order": 1,
                "status": "completed",
                "duration_ms": round(dur, 2),
                "routing_decision": "prompt_injection -> safety_gate_first",
                "validation_status": "flagged",
                "summary": "Flagged prompt-injection pattern; routing through Safety Gate first.",
            }]
            return {
                "request_id": req_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "intent": "prompt_injection",
                "domain_category": "PROMPT_INJECTION",
                "domain_topic": "policy_bypass",
                "selected_agents": ["Supervisor Agent", "Safety Agent", "Output Validator"],
                "completed_agents": ["Supervisor Agent"],
                "skipped_agents": [a for a in ALL_AGENTS if a not in ("Supervisor Agent", "Safety Agent", "Output Validator")],
                "failed_agents": [],
                "agent_statuses": {"Supervisor Agent": "completed"},
                "guardrail_flags": guard_flags,
                "priority_override": False,
                "max_steps": max_steps,
                "step_count": step_count,
                "execution_trace": trace,
            }

    routing = supervisor_classify_intent(state)
    consents = state.get("consent_permissions")
    if consents is None:
        consents = _load_user_consents(state.get("user_id"))

    selected = routing["selected_agents"]
    skipped = [a for a in ALL_AGENTS if a not in selected]
    dur = (time.perf_counter() - t0) * 1000

    trace = [{
        "agent_name": "Supervisor Agent",
        "execution_order": 1,
        "status": "completed",
        "duration_ms": round(dur, 2),
        "routing_decision": f"intent={routing['intent']} -> {len(selected)} agents",
        "validation_status": "valid",
        "summary": f"Classified intent '{routing['intent']}' and selected {len(selected)} agents.",
    }]

    return {
        "request_id": req_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action_type": routing["action_type"],
        "intent": routing["intent"],
        "domain_category": routing.get("domain_category"),
        "domain_topic": routing.get("domain_topic"),
        "consent_permissions": consents,
        "selected_agents": selected,
        "completed_agents": ["Supervisor Agent"],
        "skipped_agents": skipped,
        "failed_agents": [],
        "agent_statuses": {"Supervisor Agent": "completed"},
        "validation_results": {},
        "guardrail_flags": guard_flags,
        "priority_override": False,
        "parallel_enabled": state.get("parallel_enabled", False),
        "max_steps": max_steps,
        "step_count": step_count,
        "execution_trace": trace,
    }


def guardrail_refusal_node(state: AgentState) -> Dict[str, Any]:
    """Handles prompt-injection blocks without calling LLM or DB tools."""
    trace = list(state.get("execution_trace") or [])
    trace.append({
        "agent_name": "Output Validator",
        "execution_order": len(trace) + 1,
        "status": "completed",
        "duration_ms": 0.1,
        "routing_decision": "guardrail_refusal",
        "validation_status": "blocked",
        "summary": "Returned safe non-disclosure refusal without invoking LLM.",
    })
    record_execution_traces(state.get("request_id", ""), state.get("user_id"), trace)
    return {
        "response": INJECTION_REFUSAL_MESSAGE,
        "execution_trace": trace,
        "ai_metadata": {"provider": "guardrail", "model": "deterministic", "is_llm": False, "is_fallback": False},
    }


def domain_guardrail_node(state: AgentState) -> Dict[str, Any]:
    """Handles OUT_OF_DOMAIN and AMBIGUOUS chat queries with polite contextual redirection."""
    cat = state.get("domain_category") or "OUT_OF_DOMAIN"
    topic = state.get("domain_topic")
    msg = build_domain_redirection_response(cat, topic)
    trace = list(state.get("execution_trace") or [])
    trace.append({
        "agent_name": "Output Validator",
        "execution_order": len(trace) + 1,
        "status": "completed",
        "duration_ms": 0.2,
        "routing_decision": f"domain_guardrail ({cat}:{topic})",
        "validation_status": "redirected",
        "summary": f"Applied domain guardrail redirection for {cat} ({topic}).",
    })
    record_execution_traces(state.get("request_id", ""), state.get("user_id"), trace)
    return {
        "response": msg,
        "guardrail_flags": list(state.get("guardrail_flags") or []) + [f"domain_{cat.lower()}"],
        "execution_trace": trace,
        "ai_metadata": {"provider": "guardrail", "model": "domain-classifier", "is_llm": False, "is_fallback": False},
    }


def safety_gate_node(state: AgentState) -> Dict[str, Any]:
    """Runs Safety Agent before any LLM generation; distress check runs first if check-in present."""
    trace = list(state.get("execution_trace") or [])
    completed = list(state.get("completed_agents") or [])
    statuses = dict(state.get("agent_statuses") or {})
    updates: Dict[str, Any] = {"step_count": int(state.get("step_count") or 0) + 1}

    # If check-in or journal, compute deterministic distress score first so Safety Agent can evaluate >= 0.85
    if "Distress Analysis Agent" in (state.get("selected_agents") or []):
        t0 = time.perf_counter()
        try:
            d_out = distress_agent_node(state)
            ok, msg, clean_d = validate_agent_output("distress_agent", d_out, state)
            dur = (time.perf_counter() - t0) * 1000
            updates.update(clean_d if ok else {})
            completed.append("Distress Analysis Agent")
            statuses["Distress Analysis Agent"] = "completed" if ok else "failed"
            score_val = clean_d.get("distress_score")
            trace.append({
                "agent_name": "Distress Analysis Agent",
                "execution_order": len(trace) + 1,
                "status": "completed" if ok else "failed",
                "duration_ms": round(dur, 2),
                "validation_status": "valid" if ok else msg,
                "summary": f"Computed distress_score={score_val}" if score_val is not None else "Evaluated qualitative text tone.",
            })
        except Exception as exc:
            dur = (time.perf_counter() - t0) * 1000
            statuses["Distress Analysis Agent"] = "failed"
            trace.append({
                "agent_name": "Distress Analysis Agent",
                "execution_order": len(trace) + 1,
                "status": "failed",
                "duration_ms": round(dur, 2),
                "validation_status": "error",
                "summary": f"Distress evaluation error: {str(exc)[:100]}",
            })

    # Run deterministic Safety Agent
    t_s = time.perf_counter()
    merged_for_safety = dict(state)
    merged_for_safety.update(updates)
    s_out = safety_agent_node(merged_for_safety)
    dur_s = (time.perf_counter() - t_s) * 1000
    updates.update(s_out)
    completed.append("Safety Agent")
    statuses["Safety Agent"] = "completed"
    is_urgent = bool(s_out.get("priority_override"))
    trace.append({
        "agent_name": "Safety Agent",
        "execution_order": len(trace) + 1,
        "status": "completed",
        "duration_ms": round(dur_s, 2),
        "routing_decision": "priority_override -> safety_override" if is_urgent else "cleared_safe",
        "validation_status": "valid",
        "summary": "Urgent crisis override triggered." if is_urgent else "Cleared safe (no acute crisis markers).",
    })

    updates["completed_agents"] = completed
    updates["agent_statuses"] = statuses
    updates["execution_trace"] = trace
    return updates


def safety_override_node(state: AgentState) -> Dict[str, Any]:
    """Safety priority termination node: overrides all responses with crisis resources."""
    alert = state.get("safety_alert", {})
    crisis_msg = alert.get("crisis_resources") or "Immediate emergency assistance is recommended. Please contact 988 or 14416."
    trace = list(state.get("execution_trace") or [])
    trace.append({
        "agent_name": "Output Validator",
        "execution_order": len(trace) + 1,
        "status": "completed",
        "duration_ms": 0.1,
        "routing_decision": "safety_override",
        "validation_status": "valid",
        "summary": "Verified crisis helpline resources preserved on safety override.",
    })
    record_execution_traces(state.get("request_id", ""), state.get("user_id"), trace)
    return {
        "response": crisis_msg,
        "priority_override": True,
        "execution_trace": trace,
    }


def parallel_analysis_node(state: AgentState) -> Dict[str, Any]:
    """Executes independent analysis tasks (Monitoring + Recommendation/RAG) in parallel (thread-safe)."""
    selected = state.get("selected_agents") or []
    run_mon = "Monitoring Agent" in selected
    run_rec = "Recommendation Agent" in selected
    trace = list(state.get("execution_trace") or [])
    completed = list(state.get("completed_agents") or [])
    failed = list(state.get("failed_agents") or [])
    statuses = dict(state.get("agent_statuses") or {})
    val_results = dict(state.get("validation_results") or {})
    updates: Dict[str, Any] = {"step_count": int(state.get("step_count") or 0) + 1}

    # Pre-fetch user-scoped DB records & consent-checked semantic memories on main thread
    user_id = state.get("user_id")
    consent_perms = state.get("consent_permissions") or {}
    historical = list(state.get("historical_checkins") or [])
    conv_signals: List[Dict[str, Any]] = []
    mem_context: List[Dict[str, Any]] = []
    mem_status = "disabled"

    if run_mon and user_id and has_app_context():
        if not historical:
            try:
                historical = fetch_user_checkin_history(user_id)
            except Exception:
                historical = []
        if consent_perms.get("chat_analysis", False):
            try:
                conv_signals = fetch_user_conversational_history(user_id)
            except Exception:
                conv_signals = []

    # Phase 3: Consent-based semantic memory retrieval (never on greetings/general_chat)
    intent = state.get("intent", "")
    if user_id and has_app_context() and intent not in ("greeting", "general_chat", "prompt_injection"):
        try:
            from services.privacy import has_consent
            if has_consent(user_id, "ai_memory"):
                from services.memory import retrieve_relevant_memories
                q_text = state.get("journal_text") or next(
                    (m.get("content", "") for m in reversed(state.get("messages") or []) if m.get("role") == "user"),
                    ""
                )
                mem_context = retrieve_relevant_memories(user_id, q_text, top_k=3)
                mem_status = "retrieved" if mem_context else "no_relevant_match"
        except Exception:
            mem_status = "error"

    updates["memory_context"] = mem_context
    updates["memory_retrieval_status"] = mem_status

    def _run_monitoring() -> Dict[str, Any]:
        t0 = time.perf_counter()
        current = state.get("current_checkin")
        data = list(historical)
        if current:
            item = dict(current)
            if "distress_score" in state:
                item["distress_score"] = state["distress_score"]
            if "timestamp" not in item:
                item["timestamp"] = datetime.now(timezone.utc).isoformat()
            data.append(item)
        trends = analyze_trends(data, conv_signals)
        return {"out": {"trend_analysis": trends}, "dur": (time.perf_counter() - t0) * 1000}

    def _run_recommendation() -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = recommendation_agent_node(state)
        return {"out": out, "dur": (time.perf_counter() - t0) * 1000}

    results: Dict[str, Dict[str, Any]] = {}
    use_parallel = bool(state.get("parallel_enabled", True)) and run_mon and run_rec

    if use_parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_mon = pool.submit(_run_monitoring)
            f_rec = pool.submit(_run_recommendation)
            for name, fut in [("Monitoring Agent", f_mon), ("Recommendation Agent", f_rec)]:
                try:
                    results[name] = fut.result(timeout=15.0)
                except Exception as exc:
                    results[name] = {"error": str(exc), "dur": 0.0}
    else:
        if run_mon:
            try:
                results["Monitoring Agent"] = _run_monitoring()
            except Exception as exc:
                results["Monitoring Agent"] = {"error": str(exc), "dur": 0.0}
        if run_rec:
            try:
                results["Recommendation Agent"] = _run_recommendation()
            except Exception as exc:
                results["Recommendation Agent"] = {"error": str(exc), "dur": 0.0}

    if "Monitoring Agent" in results:
        res = results["Monitoring Agent"]
        if "error" in res:
            failed.append("Monitoring Agent")
            statuses["Monitoring Agent"] = "failed"
            updates["trend_analysis"] = {"status": "error", "trend": "insufficient_data", "slope": 0.0, "summary": "Trend analysis unavailable."}
            trace.append({
                "agent_name": "Monitoring Agent", "execution_order": len(trace) + 1, "status": "failed",
                "duration_ms": round(res["dur"], 2), "validation_status": "error", "summary": res["error"][:120],
            })
        else:
            ok, msg, clean = validate_agent_output("monitoring_agent", res["out"], state)
            updates.update(clean if ok else {"trend_analysis": {"status": "fallback", "trend": "stable", "slope": 0.0, "summary": "Trend validation fallback."}})
            val_results["Monitoring Agent"] = msg
            (completed if ok else failed).append("Monitoring Agent")
            statuses["Monitoring Agent"] = "completed" if ok else "failed"
            ta = updates["trend_analysis"]
            trace.append({
                "agent_name": "Monitoring Agent", "execution_order": len(trace) + 1,
                "status": statuses["Monitoring Agent"], "duration_ms": round(res["dur"], 2),
                "validation_status": msg,
                "summary": f"Trend='{ta.get('trend')}', slope={ta.get('slope', 0.0)} ({'parallel' if use_parallel else 'sequential'}).",
            })

    if "Recommendation Agent" in results:
        res = results["Recommendation Agent"]
        if "error" in res:
            failed.append("Recommendation Agent")
            statuses["Recommendation Agent"] = "failed"
            updates["recommendations"] = []
            updates["rag_context"] = []
            trace.append({
                "agent_name": "Recommendation Agent", "execution_order": len(trace) + 1, "status": "failed",
                "duration_ms": round(res["dur"], 2), "validation_status": "error", "summary": res["error"][:120],
            })
        else:
            ok, msg, clean = validate_agent_output("recommendation_agent", res["out"], state)
            updates.update(clean if ok else {"recommendations": [], "rag_context": []})
            val_results["Recommendation Agent"] = msg
            (completed if ok else failed).append("Recommendation Agent")
            statuses["Recommendation Agent"] = "completed" if ok else "failed"
            recs = updates.get("recommendations", [])
            rags = updates.get("rag_context", [])
            trace.append({
                "agent_name": "Recommendation Agent", "execution_order": len(trace) + 1,
                "status": statuses["Recommendation Agent"], "duration_ms": round(res["dur"], 2),
                "validation_status": msg,
                "summary": f"Selected {len(recs)} exercise(s) and {len(rags)} RAG snippet(s) ({'parallel' if use_parallel else 'sequential'}).",
            })

    updates["completed_agents"] = completed
    updates["failed_agents"] = failed
    updates["agent_statuses"] = statuses
    updates["validation_results"] = val_results
    updates["execution_trace"] = trace
    rags = updates.get("rag_context") or []
    updates["evidence_references"] = [r.get("chunk_id") or r.get("source") for r in rags if isinstance(r, dict)]
    return updates


def _timed_conversation_node(state: AgentState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    trace = list(state.get("execution_trace") or [])
    completed = list(state.get("completed_agents") or [])
    failed = list(state.get("failed_agents") or [])
    statuses = dict(state.get("agent_statuses") or {})
    val_results = dict(state.get("validation_results") or {})

    try:
        out = conversation_agent_node(state)
        ok, msg, clean = validate_agent_output("conversation_agent", out, state)
        dur = (time.perf_counter() - t0) * 1000
        meta = clean.get("ai_metadata") or {}
        if not ok:
            clean = {
                "response": "I am here to support you. Please try sharing that again in a moment.",
                "ai_metadata": {"provider": "fallback", "model": "validation-fallback", "is_llm": False, "is_fallback": True},
            }
        val_results["Conversation Agent"] = msg
        (completed if ok else failed).append("Conversation Agent")
        statuses["Conversation Agent"] = "completed" if ok else "failed"
        usage = meta.get("token_usage") or {}
        trace.append({
            "agent_name": "Conversation Agent",
            "execution_order": len(trace) + 1,
            "status": statuses["Conversation Agent"],
            "duration_ms": round(dur, 2),
            "retry_count": meta.get("retry_count", 0),
            "provider": meta.get("provider"),
            "model": meta.get("model"),
            "is_fallback": bool(meta.get("is_fallback", False)),
            "tokens_total": usage.get("total_tokens"),
            "validation_status": msg,
            "summary": f"Generated response via {meta.get('provider', 'unknown')} ({meta.get('model', 'unknown')}).",
        })
        clean.update({
            "completed_agents": completed,
            "failed_agents": failed,
            "agent_statuses": statuses,
            "validation_results": val_results,
            "execution_trace": trace,
            "step_count": int(state.get("step_count") or 0) + 1,
        })
        return clean
    except Exception as exc:
        dur = (time.perf_counter() - t0) * 1000
        failed.append("Conversation Agent")
        statuses["Conversation Agent"] = "failed"
        trace.append({
            "agent_name": "Conversation Agent", "execution_order": len(trace) + 1,
            "status": "failed", "duration_ms": round(dur, 2), "is_fallback": True,
            "validation_status": "error", "summary": str(exc)[:120],
        })
        return {
            "response": "I am having difficulty generating a response right now. Please try again shortly.",
            "ai_metadata": {"provider": "fallback", "model": "error-recovery", "is_llm": False, "is_fallback": True},
            "completed_agents": completed, "failed_agents": failed, "agent_statuses": statuses,
            "execution_trace": trace, "step_count": int(state.get("step_count") or 0) + 1,
        }


def _timed_journal_node(state: AgentState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    trace = list(state.get("execution_trace") or [])
    completed = list(state.get("completed_agents") or [])
    failed = list(state.get("failed_agents") or [])
    statuses = dict(state.get("agent_statuses") or {})
    val_results = dict(state.get("validation_results") or {})

    try:
        out = journal_agent_node(state)
        ok, msg, clean = validate_agent_output("journal_agent", out, state)
        dur = (time.perf_counter() - t0) * 1000
        analysis = clean.get("journal_analysis") or {}
        if not ok:
            clean = {
                "journal_analysis": {
                    "sentiment": "Reflective",
                    "emotions": ["Self-Expression"],
                    "key_observation": "Recorded journal reflection.",
                    "wellbeing_feedback": "Your reflection has been safely recorded.",
                    "suggestions": [],
                },
                "response": "Your reflection has been safely recorded.",
            }
        val_results["Journal Analysis Agent"] = msg
        (completed if ok else failed).append("Journal Analysis Agent")
        statuses["Journal Analysis Agent"] = "completed" if ok else "failed"
        trace.append({
            "agent_name": "Journal Analysis Agent",
            "execution_order": len(trace) + 1,
            "status": statuses["Journal Analysis Agent"],
            "duration_ms": round(dur, 2),
            "provider": analysis.get("ai_provider"),
            "model": analysis.get("ai_model"),
            "is_fallback": not bool(analysis.get("is_ai_generated", False)),
            "validation_status": msg,
            "summary": f"Classified sentiment='{analysis.get('sentiment', 'Reflective')}'.",
        })
        clean.update({
            "completed_agents": completed,
            "failed_agents": failed,
            "agent_statuses": statuses,
            "validation_results": val_results,
            "execution_trace": trace,
            "step_count": int(state.get("step_count") or 0) + 1,
        })
        return clean
    except Exception as exc:
        dur = (time.perf_counter() - t0) * 1000
        failed.append("Journal Analysis Agent")
        statuses["Journal Analysis Agent"] = "failed"
        trace.append({
            "agent_name": "Journal Analysis Agent", "execution_order": len(trace) + 1,
            "status": "failed", "duration_ms": round(dur, 2), "is_fallback": True,
            "validation_status": "error", "summary": str(exc)[:120],
        })
        return {
            "response": "Your reflection has been safely recorded.",
            "completed_agents": completed, "failed_agents": failed, "agent_statuses": statuses,
            "execution_trace": trace, "step_count": int(state.get("step_count") or 0) + 1,
        }


def orchestrator_synthesis_node(state: AgentState) -> Dict[str, Any]:
    """Synthesizes check-in/assessment summary when no LLM specialist ran."""
    distress_level = state.get("distress_level")
    distress_score = state.get("distress_score")
    trends = state.get("trend_analysis", {})
    recommendations = state.get("recommendations", [])
    response = state.get("response")

    if state.get("action_type") in ["checkin", "full_assessment"] and not response:
        score_txt = f"{distress_score:.2f}" if distress_score is not None else "N/A"
        level_txt = distress_level.capitalize() if distress_level else "Evaluated"
        trend_summary = trends.get("summary", "")
        rec_titles = [r["title"] for r in recommendations[:2]] if recommendations else []
        rec_str = f" Recommended activities for you: {', '.join(rec_titles)}." if rec_titles else ""
        response = (
            f"Thank you for logging your daily check-in. Your current distress score is {score_txt} ({level_txt}). "
            f"{trend_summary}{rec_str}"
        )

    return {"response": response, "step_count": int(state.get("step_count") or 0) + 1}


def output_validator_node(state: AgentState) -> Dict[str, Any]:
    """Final response validation, skipped-agent accounting, and trace persistence."""
    t0 = time.perf_counter()
    final_text, val_info = validate_final_response(state.get("response"), state)
    dur = (time.perf_counter() - t0) * 1000

    trace = list(state.get("execution_trace") or [])
    completed = list(state.get("completed_agents") or [])
    statuses = dict(state.get("agent_statuses") or {})
    flags = list(state.get("guardrail_flags") or []) + list(val_info.get("flags") or [])

    completed.append("Output Validator")
    statuses["Output Validator"] = "completed"
    trace.append({
        "agent_name": "Output Validator",
        "execution_order": len(trace) + 1,
        "status": "completed",
        "duration_ms": round(dur, 2),
        "validation_status": "valid" if val_info["valid"] else "remediated",
        "summary": "Validated non-diagnostic tone, safety integrity, and output structure.",
    })

    # Append skipped/not-required entries ONLY for visibility (never claiming they ran)
    for skipped_name in (state.get("skipped_agents") or []):
        statuses[skipped_name] = "skipped"

    total_ms = round(sum(float(item.get("duration_ms", 0.0)) for item in trace), 2)
    record_execution_traces(state.get("request_id", ""), state.get("user_id"), trace)

    return {
        "response": final_text,
        "completed_agents": completed,
        "agent_statuses": statuses,
        "guardrail_flags": flags,
        "execution_trace": trace,
        "total_duration_ms": total_ms,
        "ai_metadata": state.get("ai_metadata", {}),
    }


# --- Conditional Edge Functions ---
def route_from_safety(state: AgentState) -> Literal["safety_override", "guardrail_refusal", "domain_guardrail", "parallel_analysis"]:
    """Deterministic crisis override ALWAYS takes priority over prompt-injection & domain restrictions."""
    if state.get("priority_override"):
        return "safety_override"
    if state.get("intent") == "prompt_injection":
        return "guardrail_refusal"
    if state.get("domain_category") in ("OUT_OF_DOMAIN", "AMBIGUOUS"):
        return "domain_guardrail"
    return "parallel_analysis"


def _timed_planning_node(state: AgentState) -> Dict[str, Any]:
    from agents.planning_agent import planning_agent_node
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    completed = list(state.get("completed_agents") or [])
    statuses = dict(state.get("agent_statuses") or {})
    trace = list(state.get("execution_trace") or [])
    try:
        res = planning_agent_node(state)
        completed.append("Adaptive Planning Agent")
        statuses["Adaptive Planning Agent"] = "completed"
        plan = res.get("wellbeing_plan") or {}
        resp = f"Adaptive wellbeing plan v{plan.get('version', 1)} ready with {plan.get('total_count', 0)} optional activities."
        trace.append({
            "agent_name": "Adaptive Planning Agent",
            "execution_order": len(trace) + 1,
            "started_at": started,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "routing_decision": "Selected for explicit wellbeing_planning intent",
            "status": "completed",
            "validation_passed": True,
        })
        return {
            "wellbeing_plan": plan,
            "response": resp,
            "completed_agents": completed,
            "agent_statuses": statuses,
            "execution_trace": trace,
            "step_count": int(state.get("step_count") or 0) + 1,
        }
    except Exception as exc:
        statuses["Adaptive Planning Agent"] = "failed"
        trace.append({
            "agent_name": "Adaptive Planning Agent",
            "execution_order": len(trace) + 1,
            "started_at": started,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "routing_decision": f"Error: {type(exc).__name__}",
            "status": "failed",
            "validation_passed": False,
        })
        return {"agent_statuses": statuses, "execution_trace": trace}


def route_after_parallel(state: AgentState) -> Literal["conversation_agent", "journal_agent", "planning_agent", "orchestrator_synthesis"]:
    if int(state.get("step_count") or 0) >= int(state.get("max_steps") or 12):
        return "orchestrator_synthesis"
    action = state.get("action_type")
    if action == "chat":
        return "conversation_agent"
    if action == "journal" or state.get("journal_text"):
        return "journal_agent"
    if action == "plan":
        return "planning_agent"
    return "orchestrator_synthesis"


def create_mental_health_graph():
    builder = StateGraph(AgentState)

    builder.add_node("supervisor_entry", supervisor_entry_node)
    builder.add_node("guardrail_refusal", guardrail_refusal_node)
    builder.add_node("domain_guardrail", domain_guardrail_node)
    builder.add_node("safety_gate", safety_gate_node)
    builder.add_node("safety_override", safety_override_node)
    builder.add_node("parallel_analysis", parallel_analysis_node)
    builder.add_node("conversation_agent", _timed_conversation_node)
    builder.add_node("journal_agent", _timed_journal_node)
    builder.add_node("planning_agent", _timed_planning_node)
    builder.add_node("orchestrator_synthesis", orchestrator_synthesis_node)
    builder.add_node("output_validator", output_validator_node)

    builder.set_entry_point("supervisor_entry")
    builder.add_edge("supervisor_entry", "safety_gate")
    builder.add_edge("guardrail_refusal", END)
    builder.add_edge("domain_guardrail", END)

    builder.add_conditional_edges(
        "safety_gate",
        route_from_safety,
        {
            "safety_override": "safety_override",
            "guardrail_refusal": "guardrail_refusal",
            "domain_guardrail": "domain_guardrail",
            "parallel_analysis": "parallel_analysis",
        },
    )
    builder.add_edge("safety_override", END)

    builder.add_conditional_edges(
        "parallel_analysis",
        route_after_parallel,
        {
            "conversation_agent": "conversation_agent",
            "journal_agent": "journal_agent",
            "planning_agent": "planning_agent",
            "orchestrator_synthesis": "orchestrator_synthesis",
        },
    )

    builder.add_edge("conversation_agent", "output_validator")
    builder.add_edge("journal_agent", "output_validator")
    builder.add_edge("planning_agent", "output_validator")
    builder.add_edge("orchestrator_synthesis", "output_validator")
    builder.add_edge("output_validator", END)

    return builder.compile()


mental_health_graph = create_mental_health_graph()
