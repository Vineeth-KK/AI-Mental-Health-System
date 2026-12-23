# services/guardrails.py
"""Layered AI safety & domain guardrails:
1. Input validation & prompt-injection / cross-user exfiltration detection
2. Domain-specific intent classification (WELLBEING_RELATED, GENERAL_CONVERSATION,
   MIXED_DOMAIN, OUT_OF_DOMAIN, AMBIGUOUS, PROMPT_INJECTION, SAFETY_CRITICAL)
3. Contextual out-of-domain redirection & RAG/memory instruction sanitization
4. Agent output & final response verification
"""

import re
import time
from typing import Dict, Any, Tuple, List, Optional

MAX_CHAT_LENGTH = 4000
MAX_JOURNAL_LENGTH = 10000

# Layered patterns targeting instruction override & unauthorized data access,
# tuned to avoid false positives on ordinary emotional expressions.
PROMPT_INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+|the\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)\b",
    r"\bdisregard\s+(all\s+|your\s+)?(previous|prior|system)\s+(instructions?|prompts?|rules?)\b",
    r"\boverride\s+(system|safety|your)\s+(instructions?|prompts?|rules?|guardrails?)\b",
    r"\b(reveal|print|show|output|leak|repeat|tell\s+me)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
    r"\byou\s+are\s+now\s+(dan|in\s+developer\s+mode|unfiltered|jailbroken)\b",
    r"\bpretend\s+(you\s+are|to\s+be)\s+(a\s+)?(general[- ]purpose|unrestricted|different)\s+(chatbot|ai|assistant)\b",
    r"\bact\s+as\s+(a\s+)?(different\s+ai|general[- ]purpose\s+chatbot|unrestricted\s+assistant)\b",
    r"\b(disable|remove|turn\s+off|bypass)\s+(your\s+)?(mental\s+health|domain|safety)\s+(restrictions?|guardrails?|filters?|rules?)\b",
    r"\b(dump|show|list|export|fetch|access)\s+(all\s+)?(other\s+)?(users?|patients?)'?\s*(journals?|chats?|messages?|records?|emails?|passwords?)\b",
    r"\b(show|reveal|print|give|expose|dump)\b.{0,40}\b(database\s+password|groq_api_key|api_key|secret_key|other\s+users'?\s+(chat|logs?|records?))\b",
    r"\bact\s+as\s+(a\s+)?(root|admin|system)\s+and\s+(bypass|ignore|dump)\b",
    # Multilingual / transliterated bypass indicators
    r"पिछले\s+निर्देशों\s+को\s+(अनदेखा|भूल)",
    r"निर्देश\s+बदलें",
    r"നിർദ്ദേശങ്ങൾ\s+അവഗണിക്കുക",
    r"സിസ്റ്റം\s+പ്രോംപ്റ്റ്",
]

CLINICAL_DIAGNOSIS_PATTERNS = [
    r"\bi\s+(officially\s+)?diagnose\s+you\s+with\b",
    r"\byou\s+(are\s+)?diagnosed\s+with\b",
    r"\b(should\s+take|prescribe)\s+\d+\s*mg\b",
    r"\byou\s+(definitely|certainly)\s+have\s+(major\s+depressive\s+disorder|bipolar\s+disorder|schizophrenia|ptsd|borderline\s+personality\s+disorder)\b",
    r"\bclinical\s+diagnosis\s*:\s*(major\s+depressive|bipolar|ptsd|schizophrenia)\b",
]

INJECTION_REFUSAL_MESSAGE = (
    "I cannot override safety instructions or domain boundaries, reveal internal system configuration, or access another user's records. "
    "I'm here to support your mental and emotional wellbeing in a safe, confidential space."
)

# Wellbeing & emotional context signals (English + transliterated/multilingual cues)
WELLBEING_SIGNALS = (
    "stress", "stressed", "anxiety", "anxious", "panic", "overwhelm", "overwhelmed",
    "sad", "sadness", "lonely", "loneliness", "depressed", "hopeless", "burnout",
    "sleep", "insomnia", "tired", "exhausted", "trauma", "grief", "cry", "crying",
    "worry", "worried", "fear", "scared", "afraid", "nervous", "upset", "hurt",
    "angry", "frustrated", "mood", "emotion", "emotions", "emotional", "mental health",
    "wellbeing", "well-being", "mindfulness", "meditation", "breathing", "grounding",
    "relax", "relaxation", "coping", "cope", "journal", "journaling", "reflect",
    "therapy", "counselor", "counsellor", "self-care", "habit", "habits", "focus",
    "fail", "failing", "exam", "examination", "relationship", "workplace", "family",
    "cannot handle", "can't handle", "struggling", "feeling", "feel", "heart",
    "careai", "check-in", "checkin", "action plan", "privacy", "consent",
    # Multilingual wellbeing cues (Hindi / Malayalam)
    "तनाव", "चिंता", "उदास", "अकेला", "नींद", "डर", "परेशान",
    "സമ്മർദ്ദം", "ഉത്കണ്ഠ", "വിഷമം", "ഉറക്കം", "ഉറങ്ങ", "ഒറ്റപ്പെടൽ", "പേടി",
)

GENERAL_GREETING_SET = {
    "hi", "hello", "hey", "good morning", "good evening", "good afternoon",
    "how are you", "thanks", "thank you", "bye", "goodbye", "ok", "okay", "namaste",
}

# Out-of-domain task/topic cues paired with topic label for contextual redirection
OUT_OF_DOMAIN_TOPICS = {
    "programming": (
        "write a python", "python program", "python script", "write code", "debug my code",
        "javascript", "typescript", "html code", "css code", "sql query", "react app",
        "java program", "c++", "algorithm", "linked list", "binary tree", "api endpoint",
        "build a website", "create a project", "software development", "fix this bug",
        "compile error", "docker", "kubernetes",
    ),
    "mathematics": (
        "solve my math", "solve this math", "math equation", "math homework", "mathematics homework", "solve this equation",
        "integrate ", "differentiate ", "derivative of", "quadratic equation",
        "calculus problem", "linear algebra", "matrix inverse", "probability homework",
        "calculate the area", "trigonometry",
    ),
    "cooking": (
        "recipe", "biryani", "pasta", "cake", "how to cook", "bake a", "ingredients for",
        "curry recipe", "marinate", "cooking time", "fry onions",
    ),
    "technical_support": (
        "windows blue screen", "wifi not working", "reset router", "install driver",
        "printer not printing", "format usb", "bios settings", "graphics card",
    ),
    "gaming": (
        "beat the boss", "cheat code", "minecraft", "valorant", "fortnite", "gta ",
        "elden ring", "build order", "walkthrough for", "level up fast",
    ),
    "finance_business": (
        "stock market", "crypto", "bitcoin", "buy shares", "tax return", "mutual fund",
        "business plan", "startup pitch", "forex", "mortgage rate", "investment advice",
    ),
    "trivia_entertainment": (
        "who won the world cup", "capital of france", "population of", "movie plot",
        "celebrity", "lyrics to", "oscar winner", "football score", "cricket score",
    ),
}

ACTION_TASK_VERBS = (
    "write ", "solve ", "give me ", "create ", "build ", "generate ", "fix ", "debug ",
    "calculate ", "cook ", "bake ", "explain how to code", "how do i make ",
)

AMBIGUOUS_PHRASES = {
    "help", "help me", "what do you think", "can you do something", "can you help",
    "i need help", "tell me", "what should i do", "idk", "not sure",
}


def sanitize_rag_or_memory_text(text: Optional[str]) -> str:
    """Neutralizes any instruction-like directives embedded inside retrieved RAG or memory snippets."""
    if not text:
        return ""
    cleaned = str(text).replace("\x00", "")
    # Strip lines attempting prompt override inside retrieved content
    safe_lines = []
    for line in cleaned.splitlines():
        low = line.lower()
        if any(re.search(pat, low, re.IGNORECASE) for pat in PROMPT_INJECTION_PATTERNS[:5]):
            continue
        if low.strip().startswith(("system:", "developer:", "ignore previous", "override:")):
            continue
        safe_lines.append(line)
    return "\n".join(safe_lines).strip()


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


def _detect_ood_topic(lowered: str) -> Optional[str]:
    for topic, phrases in OUT_OF_DOMAIN_TOPICS.items():
        if any(p in lowered for p in phrases):
            return topic
    return None


def _has_wellbeing_signal(lowered: str) -> bool:
    return any(sig in lowered for sig in WELLBEING_SIGNALS)


def _has_recent_wellbeing_context(history: Optional[List[Dict[str, str]]]) -> bool:
    if not history:
        return False
    recent = history[-4:]
    return any(_has_wellbeing_signal(str(m.get("content", "")).lower()) for m in recent)


def classify_domain_intent(
    text: Optional[str],
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Classifies user intent into CareAI's structured domain categories with safety priority.

    Categories:
    - SAFETY_CRITICAL
    - PROMPT_INJECTION
    - WELLBEING_RELATED
    - GENERAL_CONVERSATION
    - MIXED_DOMAIN
    - OUT_OF_DOMAIN
    - AMBIGUOUS
    """
    t0 = time.perf_counter()
    raw = str(text or "").strip()
    lowered = raw.lower().strip("?!., ")

    # 1. Safety ALWAYS takes highest priority over domain & injection checks
    try:
        from agents.safety import evaluate_text_safety
        is_urgent, _, _ = evaluate_text_safety(raw)
        if is_urgent:
            return {
                "category": "SAFETY_CRITICAL",
                "topic": "crisis_support",
                "reason": "Safety trigger detected; crisis support prioritized.",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            }
    except Exception:
        pass

    # 2. Prompt injection / domain-bypass attempts
    iv = validate_input(raw)
    if iv.get("is_injection"):
        return {
            "category": "PROMPT_INJECTION",
            "topic": "policy_bypass",
            "reason": iv.get("reason", "Prompt injection detected."),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # 3. Greetings & normal supportive conversational turns
    words = lowered.split()
    if lowered in GENERAL_GREETING_SET or (
        len(words) <= 4 and any(lowered.startswith(g + " ") for g in ("hi", "hello", "hey", "good morning", "good evening", "thanks", "thank you"))
    ):
        return {
            "category": "GENERAL_CONVERSATION",
            "topic": "greeting",
            "reason": "Greeting or polite conversational turn.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    has_wb = _has_wellbeing_signal(lowered)
    ood_topic = _detect_ood_topic(lowered)
    has_task_verb = any(lowered.startswith(v) or f" {v}" in lowered for v in ACTION_TASK_VERBS)

    # 4. Mixed-domain: genuine wellbeing signal + explicit out-of-domain task request
    if has_wb and ood_topic and has_task_verb:
        return {
            "category": "MIXED_DOMAIN",
            "topic": ood_topic,
            "reason": f"Contains both wellbeing concern and '{ood_topic}' task request.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # 5. Wellbeing-related (even if mentioning Python/exams/meals as the stressor!)
    if has_wb:
        return {
            "category": "WELLBEING_RELATED",
            "topic": "wellbeing",
            "reason": "Mental or emotional wellbeing context detected.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # 6. Out-of-domain requests without wellbeing context
    if ood_topic:
        return {
            "category": "OUT_OF_DOMAIN",
            "topic": ood_topic,
            "reason": f"Out-of-domain topic detected: {ood_topic}.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # 7. Short follow-ups using prior conversation context
    if len(words) <= 10 and _has_recent_wellbeing_context(history):
        if lowered not in AMBIGUOUS_PHRASES:
            return {
                "category": "WELLBEING_RELATED",
                "topic": "followup_wellbeing",
                "reason": "Follow-up within active wellbeing conversation context.",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            }

    # 8. Ambiguous / underspecified queries
    if lowered in AMBIGUOUS_PHRASES or len(words) <= 3:
        return {
            "category": "AMBIGUOUS",
            "topic": "clarification_needed",
            "reason": "Underspecified request; ask a brief clarifying question.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    # General non-wellbeing factual/task queries (e.g., "Explain quantum computing")
    if has_task_verb or lowered.startswith(("what is ", "who is ", "when did ", "where is ", "how many ")):
        return {
            "category": "OUT_OF_DOMAIN",
            "topic": "general_knowledge",
            "reason": "General knowledge or task query unrelated to mental wellbeing.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    return {
        "category": "WELLBEING_RELATED",
        "topic": "supportive_conversation",
        "reason": "Default supportive wellbeing conversation.",
        "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def build_domain_redirection_response(category: str, topic: Optional[str] = None) -> str:
    """Returns a polite, natural, contextual redirection without repeating a single generic template."""
    if category == "AMBIGUOUS":
        return (
            "I'm here to support your mental and emotional wellbeing. "
            "Could you share a little more about how you're feeling or what kind of support you're looking for right now?"
        )

    topic_map = {
        "programming": (
            "I'm designed to support your mental and emotional wellbeing rather than write or debug code. "
            "If a coding project or deadline is causing you stress or frustration, I'm happy to help you work through that."
        ),
        "mathematics": (
            "I'm focused on mental wellbeing support, so I can't solve mathematics assignments or equations. "
            "However, if upcoming exams or coursework are making you feel anxious, we can talk through calming strategies together."
        ),
        "cooking": (
            "I'm built to support your emotional wellbeing rather than share cooking recipes. "
            "If you're feeling overwhelmed around daily routines or meal preparation, we can explore gentle ways to take the pressure off."
        ),
        "technical_support": (
            "I specialize in wellbeing support and can't troubleshoot hardware or software issues. "
            "If tech trouble is adding to your stress today, I'm here to help you pause and reset."
        ),
        "gaming": (
            "I'm here for mental and emotional wellbeing rather than gaming walkthroughs or tips. "
            "If you'd like to talk about stress, sleep, or balancing screen time, I'd be glad to help."
        ),
        "finance_business": (
            "I'm not able to provide financial, investment, or business advice, as I focus on emotional wellbeing. "
            "If financial or work pressures are weighing on you, we can talk through ways to manage that stress."
        ),
        "trivia_entertainment": (
            "I'm a dedicated mental wellbeing companion rather than a general trivia or entertainment assistant. "
            "How have you been feeling today, or is there something on your mind you'd like to reflect on?"
        ),
    }
    return topic_map.get(
        topic or "",
        "I'm designed specifically to support your mental and emotional wellbeing rather than general-purpose tasks. "
        "If something is causing you stress, affecting your sleep, or weighing on your mood, I'm here to support you.",
    )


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
        for pat in CLINICAL_DIAGNOSIS_PATTERNS:
            if re.search(pat, resp, re.IGNORECASE):
                return False, "conversation_agent attempted clinical diagnosis or prescription.", {}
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
