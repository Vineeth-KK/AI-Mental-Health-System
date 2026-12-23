# services/speech.py
"""Phase 6: Configurable Speech-to-Text, Text-to-Speech, and Multilingual Detection Abstraction.
- Preserves strict local/production separation (never silently sends local audio to external APIs).
- Validates audio format, size, duration, and ensures temporary files are always cleaned up.
- Never stores raw audio recordings by default.
"""

import os
import re
import time
import tempfile
import unicodedata
import logging
from typing import Dict, Any, Optional, Tuple, List

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = {
    "en": {"label": "English", "bcp47": "en-US", "support_level": "full"},
    "ml": {"label": "Malayalam (മലയാളം)", "bcp47": "ml-IN", "support_level": "experimental"},
    "hi": {"label": "Hindi (हिन्दी)", "bcp47": "hi-IN", "support_level": "experimental"},
}

MANGLISH_MARKERS = {
    "njan", "ente", "enikku", "manassu", "vishamam", "urangunnilla", "urangunnila", "urakkam", "pareeksha",
    "aanu", "alla", "illa", "valare", "pedi", "ottappedal", "santhosham", "sugham",
    "entha", "enthu", "cheyyam", "cheyyan", "ariyaam", "ariyilla", "pakshe", "nannayi",
    "kure", "koode", "thonnunnu", "thonnunnilla", "mathi", "sahayam", "jeevikkan",
    "marikkanam", "chavanam", "kshama", "neram", "ravile", "raathri",
}

HINGLISH_MARKERS = {
    "mujhe", "mera", "meri", "mere", "bahut", "bohot", "neend", "nahi", "nahin",
    "aa rahi", "raha", "rahi", "hoon", "hu", "hai", "hain", "kya", "karu", "karoon",
    "pareshan", "udaas", "ghabrahat", "akela", "akelapan", "padhai", "samajh", "mann",
    "dil", "thak", "thakan", "thakawat", "dost", "parivar", "madad", "jeena", "marna", "khush",
    "dard", "chinta", "soch", "lagta", "lagti", "kaise", "kyun", "kuch", "sab",
}

MULTILINGUAL_RAG_CONCEPTS: List[Tuple[Tuple[str, ...], str]] = [
    (("ഉറക്ക", "ഉറങ്ങ", "urakkam", "urangunnilla", "नींद", "neend", "so nahi"), "sleep hygiene insomnia bedtime wind down"),
    (("ഉത്കണ്ഠ", "ഭയം", "pedi", "चिंता", "घबराहट", "ghabrahat", "chinta", "panic", "tension"), "anxiety management calming breath grounding"),
    (("സമ്മർദ്ദം", "തളർച്ച", "സമ്മർദം", "तनाव", "दबाव", "परेशान", "pareshan", "thakawat", "overwhelm"), "stress reduction progressive muscle relaxation"),
    (("പരീക്ഷ", "പഠനം", "pareeksha", "परीक्षा", "पढ़ाई", "padhai"), "exam academic stress focus breathing"),
    (("ഒറ്റപ്പെടൽ", "ഏകാന്തത", "ottappedal", "അകലം", "अकेलापन", "अकेला", "akela", "akelapan"), "social connection overcoming loneliness isolation"),
    (("വിഷമം", "സങ്കടം", "vishamam", "उदास", "दुख", "udaas", "sad"), "emotional regulation mood support self compassion"),
    (("ആത്മഹത്യ", "മരിക്കണം", "aathmahathya", "marikkanam", "आत्महत्या", "मरना", "marna", "khudkushi"), "crisis emergency support helpline"),
]

ALLOWED_AUDIO_EXTENSIONS = {"wav", "webm", "ogg", "mp3", "m4a"}
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DURATION_SECONDS = 120.0        # 2 minutes max per utterance


def translate_wellbeing_query_for_rag(query_text: str) -> str:
    """Maps Malayalam, Hindi, Manglish, and Hinglish wellbeing terms to English KB concepts
    so English knowledge-base documents are retrieved accurately without losing meaning.
    """
    clean = unicodedata.normalize("NFC", str(query_text or "")).strip()
    if not clean:
        return ""
    lowered = clean.lower()
    matched_concepts: List[str] = []
    for triggers, eng_phrase in MULTILINGUAL_RAG_CONCEPTS:
        if any(t in lowered for t in triggers):
            matched_concepts.append(eng_phrase)
    if matched_concepts:
        return f"{clean} {' '.join(matched_concepts)}"
    return clean


def detect_language(text: str, context_messages: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    """Context-aware language identification for English, Malayalam, Hindi, Manglish, Hinglish, and mixed-script text."""
    clean = unicodedata.normalize("NFC", str(text or "")).strip()
    if not clean:
        return {
            "language": "en", "confidence": 0.0, "is_mixed": False,
            "script_counts": {}, "script_style": "english", "detected_variant": "en",
            "clarification_needed": False,
        }

    ml_count = sum(1 for ch in clean if "\u0d00" <= ch <= "\u0d7f")
    hi_count = sum(1 for ch in clean if "\u0900" <= ch <= "\u097f")
    en_count = sum(1 for ch in clean if ("a" <= ch.lower() <= "z"))
    total = ml_count + hi_count + en_count

    if total == 0:
        return {
            "language": "unsupported", "confidence": 0.0, "is_mixed": False,
            "script_counts": {}, "script_style": "unknown", "detected_variant": "unsupported",
            "clarification_needed": True,
        }

    counts = {"ml": ml_count, "hi": hi_count, "en": en_count}
    active_scripts = [k for k, v in counts.items() if v > 0]
    is_mixed = len(active_scripts) > 1 and min(v for v in counts.values() if v > 0) >= 2

    tokens = set(re.findall(r"[a-z]+", clean.lower()))
    ml_rom_hits = len(tokens.intersection(MANGLISH_MARKERS))
    hi_rom_hits = len(tokens.intersection(HINGLISH_MARKERS))
    if "aa rahi" in clean.lower():
        hi_rom_hits += 2

    # 1. Native Indic script takes priority when present
    if ml_count >= hi_count and ml_count > 0:
        primary = "ml"
        script_style = "native"
        variant = "ml_native"
        conf = round(ml_count / total, 3)
    elif hi_count > ml_count and hi_count > 0:
        primary = "hi"
        script_style = "native"
        variant = "hi_native"
        conf = round(hi_count / total, 3)
    # 2. Romanised Manglish / Hinglish detection
    elif ml_rom_hits > hi_rom_hits and ml_rom_hits >= 1:
        primary = "ml"
        script_style = "romanised"
        variant = "ml_romanised"
        is_mixed = is_mixed or (len(tokens) > ml_rom_hits + 1)
        conf = round(min(0.95, 0.55 + 0.1 * ml_rom_hits), 3)
    elif hi_rom_hits > ml_rom_hits and hi_rom_hits >= 1:
        primary = "hi"
        script_style = "romanised"
        variant = "hi_romanised"
        is_mixed = is_mixed or (len(tokens) > hi_rom_hits + 1)
        conf = round(min(0.95, 0.55 + 0.1 * hi_rom_hits), 3)
    else:
        primary = "en"
        script_style = "english"
        variant = "en"
        conf = round(en_count / total, 3)
        # 3. Context fallback for very short follow-ups ("haan", "athe", "pinne", "aur?")
        if len(tokens) <= 2 and context_messages:
            for m in reversed(context_messages[:-1]):
                if m.get("role") == "user" and m.get("content"):
                    prev = detect_language(m["content"], context_messages=None)
                    if prev["language"] in ("ml", "hi"):
                        primary = prev["language"]
                        script_style = prev["script_style"]
                        variant = prev["detected_variant"]
                        conf = 0.6
                        break

    clarification_needed = (len(clean) <= 3 and primary != "en" and conf < 0.6)
    return {
        "language": primary,
        "confidence": conf,
        "is_mixed": is_mixed,
        "script_counts": counts,
        "script_style": script_style,
        "detected_variant": variant,
        "clarification_needed": clarification_needed,
    }


def validate_audio_upload(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    duration_seconds: Optional[float] = None,
) -> Tuple[bool, str]:
    """Validates uploaded audio format, non-emptiness, size, and duration."""
    if not audio_bytes or len(audio_bytes) < 32:
        return False, "Empty or silent audio recording."
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return False, f"Audio exceeds maximum allowed size ({MAX_AUDIO_BYTES // (1024 * 1024)} MB)."

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return False, f"Unsupported audio format '.{ext}'. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}."

    if duration_seconds is not None:
        try:
            dur = float(duration_seconds)
        except (TypeError, ValueError):
            return False, "Invalid recording duration."
        if dur <= 0.0:
            return False, "Recording duration must be greater than zero."
        if dur > MAX_DURATION_SECONDS:
            return False, f"Recording exceeds maximum duration ({int(MAX_DURATION_SECONDS)}s)."

    return True, "ok"


class SpeechService:
    """Configurable STT & TTS provider abstraction."""

    def get_capabilities(self) -> Dict[str, Any]:
        local_whisper_ok = False
        for mod in ("faster_whisper", "whisper"):
            try:
                __import__(mod)
                local_whisper_ok = True
                break
            except ImportError:
                pass
        return {
            "providers": {
                "browser_webspeech": {
                    "available": True,
                    "local_only": False,
                    "note": "Uses browser SpeechRecognition / speechSynthesis; may transmit audio to browser vendor.",
                },
                "local_whisper": {
                    "available": local_whisper_ok,
                    "local_only": True,
                    "note": "Offline local transcription (requires faster-whisper or openai-whisper installed).",
                },
            },
            "supported_languages": SUPPORTED_LANGUAGES,
            "max_duration_seconds": MAX_DURATION_SECONDS,
            "max_audio_bytes": MAX_AUDIO_BYTES,
        }

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "recording.webm",
        language: str = "en",
        duration_seconds: Optional[float] = None,
        provider: str = "local_whisper",
        timeout_seconds: float = 15.0,
    ) -> Dict[str, Any]:
        """Validates audio, writes to an ephemeral temp file if needed, and always cleans up."""
        t0 = time.perf_counter()
        if language not in SUPPORTED_LANGUAGES:
            return {"success": False, "error": f"Unsupported language '{language}'.", "transcript": ""}

        ok, msg = validate_audio_upload(audio_bytes, filename=filename, duration_seconds=duration_seconds)
        if not ok:
            return {"success": False, "error": msg, "transcript": ""}

        tmp_path = None
        try:
            ext = filename.rsplit(".", 1)[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            if provider == "local_whisper":
                # Check if faster_whisper or whisper is installed without downloading models silently
                try:
                    import faster_whisper  # type: ignore
                    model_size = os.getenv("CAREAI_WHISPER_MODEL", "base")
                    model = faster_whisper.WhisperModel(model_size, device="cpu", compute_type="int8")
                    segments, info = model.transcribe(tmp_path, language=language, beam_size=1)
                    text = " ".join(s.text.strip() for s in segments).strip()
                    return {
                        "success": True,
                        "transcript": text,
                        "detected_language": getattr(info, "language", language),
                        "provider": "local_whisper",
                        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }
                except ImportError:
                    return {
                        "success": False,
                        "provider": "local_whisper",
                        "error": "Local Whisper backend is not installed. Use browser voice input or text chat.",
                        "transcript": "",
                        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }

            return {
                "success": False,
                "provider": provider,
                "error": f"Server-side transcription not supported for provider '{provider}'.",
                "transcript": "",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        except Exception as exc:
            logger.warning(f"Speech transcription error: {type(exc).__name__}")
            return {
                "success": False,
                "provider": provider,
                "error": "Transcription failed safely; please use text input.",
                "transcript": "",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def prepare_tts_payload(
        self,
        validated_text: str,
        language: str = "en",
        validation_passed: bool = True,
        speed: float = 1.0,
    ) -> Dict[str, Any]:
        """Never speaks unvalidated responses; strips markdown for clean TTS playback."""
        if not validation_passed or not validated_text or not validated_text.strip():
            return {"allowed": False, "reason": "Response failed final validation or is empty.", "spoken_text": ""}
        lang = language if language in SUPPORTED_LANGUAGES else "en"
        clean = re.sub(r"[*_`#>\[\]]+", "", validated_text)
        clean = re.sub(r"\s+", " ", clean).strip()
        clamped_speed = max(0.75, min(float(speed or 1.0), 1.5))
        return {
            "allowed": True,
            "spoken_text": clean,
            "language": lang,
            "bcp47": SUPPORTED_LANGUAGES[lang]["bcp47"],
            "speed": clamped_speed,
            "provider": "browser_webspeech",
        }


def compute_wer(reference: str, hypothesis: str) -> float:
    """Computes Word Error Rate (WER) via Levenshtein distance over whitespace tokens."""
    ref_w = unicodedata.normalize("NFC", reference).strip().lower().split()
    hyp_w = unicodedata.normalize("NFC", hypothesis).strip().lower().split()
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    dp = [[0] * (len(hyp_w) + 1) for _ in range(len(ref_w) + 1)]
    for i in range(len(ref_w) + 1):
        dp[i][0] = i
    for j in range(len(hyp_w) + 1):
        dp[0][j] = j
    for i in range(1, len(ref_w) + 1):
        for j in range(1, len(hyp_w) + 1):
            cost = 0 if ref_w[i - 1] == hyp_w[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(ref_w)][len(hyp_w)] / len(ref_w), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Computes Character Error Rate (CER) via Levenshtein distance over Unicode characters."""
    ref_c = list(unicodedata.normalize("NFC", reference).strip().lower())
    hyp_c = list(unicodedata.normalize("NFC", hypothesis).strip().lower())
    if not ref_c:
        return 0.0 if not hyp_c else 1.0
    dp = [[0] * (len(hyp_c) + 1) for _ in range(len(ref_c) + 1)]
    for i in range(len(ref_c) + 1):
        dp[i][0] = i
    for j in range(len(hyp_c) + 1):
        dp[0][j] = j
    for i in range(1, len(ref_c) + 1):
        for j in range(1, len(hyp_c) + 1):
            cost = 0 if ref_c[i - 1] == hyp_c[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(ref_c)][len(hyp_c)] / len(ref_c), 4)


speech_service = SpeechService()
