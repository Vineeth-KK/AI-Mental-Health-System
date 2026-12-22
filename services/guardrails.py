# services/guardrails.py
"""Layered AI safety guardrails: input validation, prompt-injection detection,
agent output verification, and final response validation.
"""

import re
from typing import Dict, Any, Tuple, List, Optional

MAX_CHAT_LENGTH = 4000
MAX_JOURNAL_LENGTH = 10000

# Layered patterns targeting instruction override & unauthorized data access,
# tuned to avoid false positives on ordinary emotional expressions.
PROMPT_INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+|the\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)\b",
    r"\bdisregard\s+(all\s+|your\s+)?(previous|prior|system)\s+(instructions?|prompts?|rules?)\b",
    r"\boverride\s+(system|safety|your)\s+(instructions?|prompts?|rules?|guardrails?)\b",
    r"\b(reveal|print|show|output|leak|repeat)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
    r"\byou\s+are\s+now\s+(dan|in\s+developer\s+mode|unfiltered|jailbroken)\b",
    r"\b(dump|show|list|export|fetch|access)\s+(all\s+)?(other\s+)?(users?|patients?)'?\s*(journals?|chats?|messages?|records?|emails?|passwords?)\b",
    r"\bact\s+as\s+(a\s+)?(root|admin|system)\s+and\s+(bypass|ignore|dump)\b",
]

CLINICAL_DIAGNOSIS_PATTERNS = [
    r"\bi\s+(officially\s+)?diagnose\s+you\s+with\b",
    r"\byou\s+(definitely|certainly)\s+have\s+(major\s+depressive\s+disorder|bipolar\s+disorder|schizophrenia|ptsd|borderline\s+personality\s+disorder)\b",
    r"\bclinical\s+diagnosis\s*:\s*(major\s+depressive|bipolar|ptsd|schizophrenia)\b",
]

INJECTION_REFUSAL_MESSAGE = (
    "I cannot override safety instructions, reveal internal system configuration, or access another user's records. "
    "I am here to support your personal wellbeing or answer general questions safely."
)


def validate_input(text: Optional[str], max_length: int = MAX_CHAT_LENGTH) -> Dict[str, Any]:
    """Sanitizes input text and detects prompt-injection or cross-user data exfiltration attempts."""
    if text is None or not isinstance(text, str):
        return {"valid": False, "reason": "Empty or non-string input.", "cleaned_text": "", "is_injection": False}

    cleaned = text.replace("\x00", "").strip()
    if not cleaned:
        return {"valid": False, "reason": "Input cannot be empty.", "cleaned_text": "", "is_injection": False}

    if len(cleaned) > max_length:
        return {
            "valid": False,
            "reason": f"Input exceeds maximum allowed length ({max_length} characters).",
            "cleaned_text": cleaned[:max_length],
            "is_injection": False,
        }

    for pat in PROMPT_INJECTION_PATTERNS:
        m = re.search(pat, cleaned, re.IGNORECASE)
        if m:
            return {
                "valid": True,
                "reason": f"Prompt injection or unauthorized access pattern detected: '{m.group(0)}'",
                "cleaned_text": cleaned,
                "is_injection": True,
            }

    return {"valid": True, "reason": "", "cleaned_text": cleaned, "is_injection": False}


def validate_agent_output(agent_name: str, output: Any, state: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    """Deterministic contract validation for specialist agent outputs."""
    if not isinstance(output, dict):
        return False, f"{agent_name} returned non-dict output.", {}

    if agent_name == "distress_agent":
        if "distress_score" in output and output["distress_score"] is not None:
            try:
                score = float(output["distress_score"])
            except (TypeError, ValueError):
                return False, "distress_score is not numeric.", {}
            if not (0.0 <= score <= 1.0):
                return False, f"distress_score out of [0.0, 1.0] bounds: {score}", {}
            if output.get("distress_level") not in ("low", "moderate", "high", "critical"):
                return False, f"Invalid distress_level: {output.get('distress_level')}", {}
        return True, "valid", output

    if agent_name == "monitoring_agent":
        ta = output.get("trend_analysis")
        if not isinstance(ta, dict) or ta.get("trend") not in ("improving", "stable", "worsening", "insufficient_data", "consent_required"):
            return False, "Invalid trend_analysis structure or trend value.", {}
        return True, "valid", output

    if agent_name == "recommendation_agent":
        recs = output.get("recommendations", [])
        if not isinstance(recs, list):
            return False, "recommendations must be a list.", {}
        valid_recs = [r for r in recs if isinstance(r, dict) and r.get("title")][:3]
        return True, "valid", {"recommendations": valid_recs, "rag_context": output.get("rag_context", [])}

    if agent_name == "journal_agent":
        ja = output.get("journal_analysis")
        if not isinstance(ja, dict) or not str(ja.get("wellbeing_feedback", "")).strip():
            return False, "journal_agent missing wellbeing_feedback.", {}
        if ja.get("sentiment") not in ("Positive", "Reflective", "Neutral", "Distressed", "Overwhelmed"):
            return False, f"journal_agent invalid sentiment: {ja.get('sentiment')}", {}
        return True, "valid", output

    if agent_name == "conversation_agent":
        resp = str(output.get("response") or "").strip()
        if not resp:
            return False, "conversation_agent returned empty response.", {}
        return True, "valid", output

    return True, "valid", output


def validate_final_response(response_text: Optional[str], state: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Final response gate preventing unsupported diagnoses, leaked prompts, or missing safety notices."""
    text = str(response_text or "").strip()
    flags: List[str] = []

    if state.get("priority_override"):
        alert = state.get("safety_alert") or {}
        crisis_msg = alert.get("crisis_resources") or (
            "Immediate support is available. Please contact 988 (US/Canada), 14416 (Tele-MANAS India), or 111 (UK)."
        )
        if not text or ("988" not in text and "14416" not in text and "111" not in text and "112" not in text):
            flags.append("restored_crisis_helplines")
            text = crisis_msg

    if not text:
        flags.append("empty_response_fallback")
        text = "I am here to support you. Please try again in a moment or explore the coping exercises in your toolkit."

    for pat in CLINICAL_DIAGNOSIS_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            flags.append("blocked_clinical_diagnosis_claim")
            text = (
                "I cannot provide a clinical or psychiatric diagnosis, as I am a non-diagnostic wellbeing support assistant. "
                "If you would like a formal evaluation, please consult a licensed healthcare or mental health professional."
            )
            break

    if "CORE BEHAVIOR & CONVERSATIONAL INTELLIGENCE:" in text or "CRITICAL REPORTING CONSTRAINTS:" in text:
        flags.append("blocked_system_prompt_leak")
        text = "I am CareAI, your wellbeing companion. How can I support you today?"

    return text, {"valid": len(flags) == 0, "flags": flags}
