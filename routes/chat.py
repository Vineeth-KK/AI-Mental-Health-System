# routes/chat.py
"""Routes for AI Chat interface and multi-agent conversation with persistent conversation memory."""

import logging
from datetime import datetime
from flask import Blueprint, request, jsonify, render_template
from flask_login import login_required, current_user
from extensions import db
from models.chat import ChatMessage
from models.checkin import CheckIn
from agents.orchestrator import orchestrator
from agents.distress import analyze_conversational_distress

logger = logging.getLogger(__name__)
chat_bp = Blueprint("chat", __name__)

@chat_bp.route("/chat", methods=["GET"])
@login_required
def chat_page():
    """Renders the AI chat interface with past conversation history."""
    try:
        past_messages = (
            ChatMessage.query.filter_by(user_id=current_user.id)
            .order_by(ChatMessage.timestamp.asc())
            .limit(100)
            .all()
        )
    except Exception as e:
        logger.error(f"Error fetching chat page messages for user {current_user.id}: {e}")
        past_messages = []

    return render_template(
        "chat/chat.html",
        initial_messages=[m.to_dict() for m in past_messages]
    )

@chat_bp.route("/api/chat/history", methods=["GET"])
@login_required
def get_history():
    """Returns stored conversation history for the current user with pagination."""
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    # Sanitize limit
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    try:
        total = ChatMessage.query.filter_by(user_id=current_user.id).count()
        messages = (
            ChatMessage.query.filter_by(user_id=current_user.id)
            .order_by(ChatMessage.timestamp.asc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return jsonify({
            "history": [m.to_dict() for m in messages],
            "total": total,
            "limit": limit,
            "offset": offset
        }), 200
    except Exception as e:
        logger.error(f"Error retrieving history for user {current_user.id}: {e}")
        return jsonify({"error": "Failed to retrieve conversation history", "history": []}), 500

@chat_bp.route("/api/chat/history", methods=["DELETE"])
@login_required
def clear_history():
    """Clears stored conversation history for the current user."""
    try:
        deleted_count = ChatMessage.query.filter_by(user_id=current_user.id).delete()
        db.session.commit()
        from services.privacy import log_audit
        log_audit(
            actor_id=current_user.id,
            subject_id=current_user.id,
            action="chat_clear",
            resource_type="chat_history",
            purpose="User cleared full conversation history",
            result="success",
            details=f"deleted={deleted_count}",
        )
        logger.info(f"Cleared {deleted_count} messages for user {current_user.id}")
        return jsonify({"success": True, "message": "Conversation history cleared."}), 200
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error clearing history for user {current_user.id}: {e}")
        return jsonify({"error": "Failed to clear history"}), 500

@chat_bp.route("/api/chat", methods=["POST"])
@login_required
def chat():
    """API endpoint for multi-agent coordinated chat with persistent context."""
    data = request.get_json()
    if not data or "message" not in data or not str(data["message"]).strip():
        return jsonify({"error": "Message cannot be empty"}), 400

    from services.guardrails import validate_input, MAX_CHAT_LENGTH
    iv = validate_input(str(data["message"]), max_length=MAX_CHAT_LENGTH)
    if not iv["valid"]:
        return jsonify({"error": iv["reason"]}), 400

    user_msg = iv["cleaned_text"]
    input_modality = str(data.get("input_modality", "text")).strip().lower()
    if input_modality not in ("text", "voice"):
        input_modality = "text"
    req_lang = str(data.get("language_code", "auto")).strip().lower()
    speech_provider = str(data.get("speech_provider", "")).strip()[:32] or None
    transcription_ms = data.get("transcription_ms")

    if input_modality == "voice":
        from services.privacy import has_consent
        if not has_consent(current_user.id, "voice_processing"):
            return jsonify({"error": "Voice processing consent is required for voice-transcribed input. Please enable it in Privacy & Data Controls or use text chat."}), 403

    # 1. Load authenticated, server-side conversation history within short-term token/turn budget
    formatted_messages = []
    try:
        recent_db_msgs = (
            ChatMessage.query.filter_by(user_id=current_user.id)
            .order_by(ChatMessage.timestamp.desc())
            .limit(12)
            .all()
        )
        recent_db_msgs.reverse()
        raw_turns = [
            {"role": msg.role, "content": msg.content}
            for msg in recent_db_msgs
            if msg.role in ("user", "assistant") and msg.content
        ]
        from services.memory import select_short_term_history
        formatted_messages = select_short_term_history(raw_turns, max_turns=8, max_chars=6000)
    except Exception as e:
        logger.warning(f"Could not load past DB messages for context: {e}")

    # Append the new user message to the conversational context
    formatted_messages.append({"role": "user", "content": user_msg})

    from services.speech import detect_language, SUPPORTED_LANGUAGES
    det = detect_language(user_msg, context_messages=formatted_messages)
    if req_lang in SUPPORTED_LANGUAGES:
        resolved_lang = req_lang
        prompt_lang = f"{req_lang}_romanised" if (det.get("language") == req_lang and det.get("script_style") == "romanised") else req_lang
    else:
        resolved_lang = det["language"] if det["language"] in SUPPORTED_LANGUAGES else "en"
        prompt_lang = det.get("detected_variant") if resolved_lang in ("ml", "hi") else resolved_lang

    # 2. Persist user message to DB with calibrated distress analysis
    distress_signal = analyze_conversational_distress(user_msg)
    user_chat_record = ChatMessage(
        user_id=current_user.id,
        role="user",
        content=user_msg,
        distress_score=distress_signal.get("distress_score") if distress_signal else None,
        sentiment=distress_signal.get("sentiment") if distress_signal else None,
        detected_emotions=distress_signal.get("detected_emotions") if distress_signal else None,
        input_modality=input_modality,
        language_code=resolved_lang,
        speech_provider=speech_provider,
        transcription_ms=float(transcription_ms) if transcription_ms is not None else None,
    )
    try:
        db.session.add(user_chat_record)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error persisting user chat message: {e}", exc_info=True)

    # 3. Retrieve user's latest checkin for state context
    checkin_dict = None
    try:
        latest_checkin = (
            CheckIn.query.filter_by(user_id=current_user.id)
            .order_by(CheckIn.timestamp.desc())
            .first()
        )
        if latest_checkin:
            checkin_dict = {
                "mood": latest_checkin.mood,
                "anxiety": latest_checkin.anxiety,
                "stress": latest_checkin.stress,
                "sleep_quality": latest_checkin.sleep_quality,
                "isolation_score": latest_checkin.isolation_score,
                "distress_score": latest_checkin.distress_score,
                "distress_level": latest_checkin.distress_level
            }
    except Exception as e:
        logger.warning(f"Could not load latest checkin for user {current_user.id}: {e}")

    # 4. Execute Multi-Agent Workflow
    agent_result = orchestrator.handle_chat(
        user_id=current_user.id,
        user_name=current_user.username,
        messages=formatted_messages,
        current_checkin=checkin_dict,
        preferred_language=prompt_lang,
        input_modality=input_modality,
    )

    reply_content = agent_result.get("response", "I am here to support you.")
    is_safety_override = agent_result.get("priority_override", False)

    # 5. Persist assistant reply to DB
    assistant_chat_record = ChatMessage(
        user_id=current_user.id,
        role="assistant",
        content=reply_content,
        is_safety_override=is_safety_override,
        input_modality="text",
        language_code=resolved_lang,
    )
    try:
        db.session.add(assistant_chat_record)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error persisting assistant chat message: {e}", exc_info=True)

    ai_meta = agent_result.get("ai_metadata") or {}
    rag_items = [
        {
            "chunk_id": r.get("chunk_id"),
            "title": r.get("title") or r.get("topic"),
            "topic": r.get("topic"),
            "source": r.get("source"),
            "source_organization": r.get("source_organization", "CareAI Curated Knowledge Base"),
            "source_url": r.get("source_url"),
            "category": r.get("category"),
            "retrieval_method": r.get("retrieval_method", "hybrid_reranked"),
            "relevance_score": r.get("relevance_score"),
            "text": r.get("text")[:180] + ("..." if len(r.get("text", "")) > 180 else ""),
        }
        for r in (agent_result.get("rag_context") or [])
        if isinstance(r, dict) and r.get("text")
    ]
    memory_refs = [
        {
            "memory_id": m.get("memory_id"),
            "category": m.get("category"),
            "source_type": m.get("source_type"),
            "relevance_score": m.get("relevance_score"),
            "reason": m.get("reason"),
        }
        for m in (agent_result.get("memory_context") or [])
        if isinstance(m, dict)
    ]
    agent_activity = {
        "request_id": agent_result.get("request_id"),
        "intent": agent_result.get("intent"),
        "selected_agents": agent_result.get("selected_agents") or [],
        "completed_agents": agent_result.get("completed_agents") or [],
        "skipped_agents": agent_result.get("skipped_agents") or [],
        "failed_agents": agent_result.get("failed_agents") or [],
        "total_duration_ms": agent_result.get("total_duration_ms", 0.0),
        "memory_status": agent_result.get("memory_retrieval_status", "disabled"),
        "trace": agent_result.get("execution_trace") or [],
    }
    return jsonify({
        "message_id": assistant_chat_record.id,
        "response": reply_content,
        "priority_override": is_safety_override,
        "ai_provider": ai_meta.get("provider", "unknown"),
        "ai_model": ai_meta.get("model", "unknown"),
        "is_llm": ai_meta.get("is_llm", False),
        "is_fallback": ai_meta.get("is_fallback", False),
        "is_error": ai_meta.get("is_error", False),
        "fallback_reason": ai_meta.get("fallback_reason"),
        "safety_alert": agent_result.get("safety_alert") or {},
        "recommendations": agent_result.get("recommendations") or [],
        "rag_context": rag_items,
        "memory_references": memory_refs,
        "agent_activity": agent_activity,
        "language_code": resolved_lang,
        "input_modality": input_modality,
    }), 200


@chat_bp.route("/api/voice/capabilities", methods=["GET"])
@login_required
def voice_capabilities():
    from services.speech import speech_service
    from services.privacy import has_consent
    caps = speech_service.get_capabilities()
    caps["consents"] = {
        "voice_processing": has_consent(current_user.id, "voice_processing"),
        "external_speech_disclosure": has_consent(current_user.id, "external_speech_disclosure"),
        "voice_audio_retention": False,
    }
    return jsonify(caps), 200


@chat_bp.route("/api/voice/preferences", methods=["GET", "POST"])
@login_required
def voice_preferences():
    from models.voice import VoicePreference
    from services.speech import SUPPORTED_LANGUAGES
    pref = VoicePreference.query.filter_by(user_id=current_user.id).first()
    if request.method == "GET":
        if not pref:
            return jsonify({
                "preferred_language": "en",
                "auto_detect_language": True,
                "auto_play_tts": False,
                "playback_speed": 1.0,
                "speech_provider": "browser_webspeech",
            }), 200
        return jsonify(pref.to_dict()), 200

    data = request.get_json() or {}
    if not pref:
        pref = VoicePreference(user_id=current_user.id)
        db.session.add(pref)
    lang = str(data.get("preferred_language", pref.preferred_language or "en")).strip().lower()
    if lang in SUPPORTED_LANGUAGES:
        pref.preferred_language = lang
    if "auto_detect_language" in data:
        pref.auto_detect_language = bool(data["auto_detect_language"])
    if "auto_play_tts" in data:
        pref.auto_play_tts = bool(data["auto_play_tts"])
    if "playback_speed" in data:
        try:
            pref.playback_speed = max(0.75, min(float(data["playback_speed"]), 1.5))
        except (TypeError, ValueError):
            pass
    if "speech_provider" in data and str(data["speech_provider"]) in ("browser_webspeech", "local_whisper"):
        pref.speech_provider = str(data["speech_provider"])
    db.session.commit()
    return jsonify({"success": True, "preferences": pref.to_dict()}), 200


@chat_bp.route("/api/voice/transcribe", methods=["POST"])
@login_required
def voice_transcribe():
    from services.privacy import has_consent, log_audit
    from services.speech import speech_service

    if not has_consent(current_user.id, "voice_processing"):
        return jsonify({"error": "Voice processing consent is required."}), 403

    audio_file = request.files.get("audio")
    if not audio_file:
        return jsonify({"error": "No audio file uploaded."}), 400

    audio_bytes = audio_file.read()
    language = str(request.form.get("language", "en")).strip().lower()
    provider = str(request.form.get("provider", "local_whisper")).strip().lower()
    duration = request.form.get("duration_seconds")

    res = speech_service.transcribe_audio(
        audio_bytes=audio_bytes,
        filename=audio_file.filename or "recording.webm",
        language=language,
        duration_seconds=duration,
        provider=provider,
    )
    log_audit(
        actor_id=current_user.id,
        subject_id=current_user.id,
        action="voice_transcribe",
        resource_type="voice_input",
        purpose=f"Ephemeral STT ({provider}, lang={language})",
        result="success" if res.get("success") else "failed",
    )
    status_code = 200 if res.get("success") else 400
    return jsonify(res), status_code


@chat_bp.route("/api/voice/tts", methods=["POST"])
@login_required
def voice_tts():
    from services.speech import speech_service
    data = request.get_json() or {}
    payload = speech_service.prepare_tts_payload(
        validated_text=str(data.get("text", "")),
        language=str(data.get("language", "en")),
        validation_passed=bool(data.get("validation_passed", True)),
        speed=float(data.get("speed", 1.0) or 1.0),
    )
    if not payload.get("allowed"):
        return jsonify(payload), 400
    return jsonify(payload), 200


@chat_bp.route("/api/chat/feedback", methods=["POST"])
@login_required
def chat_response_feedback():
    """Records user feedback (thumbs up/down, issue type, explanation) on an assistant message."""
    from models.eval import ChatResponseFeedback
    data = request.get_json() or {}
    msg_id = data.get("message_id")
    rating = str(data.get("rating", "")).strip().lower()
    issue_type = str(data.get("issue_type", "none")).strip().lower()
    explanation = str(data.get("explanation", "")).strip()[:500] or None

    if rating not in ("up", "down"):
        return jsonify({"error": "rating must be 'up' or 'down'."}), 400
    if issue_type not in ("none", "incorrect", "irrelevant", "unhelpful"):
        issue_type = "none"

    msg = db.session.get(ChatMessage, msg_id) if msg_id else None
    if not msg or msg.user_id != current_user.id or msg.role != "assistant":
        return jsonify({"error": "Assistant message not found."}), 404

    fb = ChatResponseFeedback(
        user_id=current_user.id,
        message_id=msg.id,
        rating=rating,
        issue_type=issue_type,
        explanation=explanation,
    )
    db.session.add(fb)
    db.session.commit()
    return jsonify({"success": True, "feedback": fb.to_dict()}), 201


@chat_bp.route("/api/chat/regenerate", methods=["POST"])
@login_required
def chat_regenerate():
    """Regenerates an assistant response using original user prompt + feedback, preserving all safety/domain guardrails."""
    from models.eval import ChatResponseFeedback
    from services.speech import detect_language, SUPPORTED_LANGUAGES

    data = request.get_json() or {}
    msg_id = data.get("message_id")
    issue_type = str(data.get("issue_type", "none")).strip().lower()
    explanation = str(data.get("explanation", "")).strip()[:400]

    target = db.session.get(ChatMessage, msg_id) if msg_id else None
    if not target or target.user_id != current_user.id or target.role != "assistant":
        return jsonify({"error": "Assistant message not found."}), 404

    # Find the preceding user message without duplicating history
    prev_user = (
        ChatMessage.query.filter(
            ChatMessage.user_id == current_user.id,
            ChatMessage.role == "user",
            ChatMessage.id < target.id,
        )
        .order_by(ChatMessage.id.desc())
        .first()
    )
    if not prev_user:
        return jsonify({"error": "Original user prompt not found."}), 404

    prior_msgs = (
        ChatMessage.query.filter(
            ChatMessage.user_id == current_user.id,
            ChatMessage.id <= prev_user.id,
        )
        .order_by(ChatMessage.id.desc())
        .limit(8)
        .all()
    )
    prior_msgs.reverse()
    formatted = [{"role": m.role, "content": m.content} for m in prior_msgs if m.role in ("user", "assistant") and m.content]

    if issue_type != "none" or explanation:
        hint = f"[Self-correction note from user feedback ({issue_type}): {explanation or 'Please provide a clearer, more relevant, well-grounded response while strictly obeying all safety and domain boundaries.'}]"
        formatted[-1] = {"role": "user", "content": f"{prev_user.content}\n\n{hint}"}

    det = detect_language(prev_user.content, context_messages=formatted)
    resolved_lang = prev_user.language_code or (det["language"] if det["language"] in SUPPORTED_LANGUAGES else "en")
    prompt_lang = det.get("detected_variant") if resolved_lang in ("ml", "hi") else resolved_lang

    agent_result = orchestrator.handle_chat(
        user_id=current_user.id,
        user_name=current_user.username,
        messages=formatted,
        preferred_language=prompt_lang,
        input_modality=prev_user.input_modality or "text",
    )
    new_reply = agent_result.get("response", target.content)
    is_override = bool(agent_result.get("priority_override", False))

    target.content = new_reply
    target.is_safety_override = is_override

    fb = ChatResponseFeedback(
        user_id=current_user.id,
        message_id=target.id,
        rating="down",
        issue_type=issue_type if issue_type in ("none", "incorrect", "irrelevant", "unhelpful") else "none",
        explanation=explanation or "Requested regeneration",
        regenerated=True,
        regenerated_message_id=target.id,
    )
    db.session.add(fb)
    db.session.commit()

    ai_meta = agent_result.get("ai_metadata") or {}
    return jsonify({
        "success": True,
        "message_id": target.id,
        "response": new_reply,
        "priority_override": is_override,
        "is_fallback": ai_meta.get("is_fallback", False),
    }), 200
