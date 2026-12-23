# agents/recommendation.py
"""Agent 6: Recommendation Agent.
Retrieves evidence-based educational materials through RAG (ChromaDB)
and matches user distress indicators to structured wellbeing coping activities.
"""

from typing import List, Dict, Any, Optional, Tuple
from agents.state import AgentState
from services.rag import rag_service

WELLBEING_EXERCISES = {
    "anxiety": [
        {
            "title": "5-4-3-2-1 Sensory Grounding",
            "category": "Anxiety Management",
            "duration": "5 minutes",
            "steps": "Name 5 things you can see, 4 things you can touch, 3 things you can hear, 2 things you can smell, and 1 positive thought.",
            "benefit": "Interrupts the panic loop and re-anchors your nervous system in the present moment."
        },
        {
            "title": "4-7-8 Parasympathetic Breathing",
            "category": "Stress & Anxiety",
            "duration": "3 minutes",
            "steps": "Inhale through nose for 4 counts, hold gently for 7 counts, exhale through mouth for 8 counts. Repeat 4 cycles.",
            "benefit": "Slows heart rate and stimulates the vagus nerve to reduce physical tension."
        }
    ],
    "stress": [
        {
            "title": "Progressive Muscle Relaxation (PMR)",
            "category": "Stress Reduction",
            "duration": "10 minutes",
            "steps": "Tense muscle groups (feet, calves, thighs, shoulders) for 5 seconds, then consciously release for 15 seconds.",
            "benefit": "Discharges stored somatic stress and promotes physical release."
        },
        {
            "title": "Thought Categorization & Reframing",
            "category": "Cognitive Wellbeing",
            "duration": "10 minutes",
            "steps": "Separate problems into 'Within My Control' vs 'Outside My Control'. Focus energy strictly on one small actionable step.",
            "benefit": "Reduces cognitive overload and feelings of helplessness."
        }
    ],
    "sleep": [
        {
            "title": "Evening Digital Sunset Protocol",
            "category": "Sleep Hygiene",
            "duration": "45 minutes before bed",
            "duration_minutes": 15,
            "steps": "Turn off screens, lower bedroom lights, keep room cool (~19°C / 66°F), and read or listen to gentle audio.",
            "benefit": "Prevents blue light suppression of natural melatonin release."
        },
        {
            "title": "2-Minute Bedtime Worry Purge",
            "category": "Sleep Hygiene",
            "duration": "2 minutes",
            "duration_minutes": 2,
            "steps": "Write down tomorrow's top 2 tasks or worries on paper before lying down, then close the notebook.",
            "benefit": "Offloads working memory so racing thoughts do not delay sleep onset."
        }
    ],
    "isolation": [
        {
            "title": "Micro-Connection Reach-Out",
            "category": "Social Wellbeing",
            "duration": "2 minutes",
            "duration_minutes": 2,
            "steps": "Send a short check-in message to a friend or family member: 'Thinking of you, hope you are having a pleasant day!'",
            "benefit": "Breaks the isolation loop with zero social pressure."
        },
        {
            "title": "Shared-Space Study or Tea Break",
            "category": "Social Wellbeing",
            "duration": "15 minutes",
            "duration_minutes": 15,
            "steps": "Spend 15 minutes in a quiet cafe, library, or family common area instead of staying completely alone.",
            "benefit": "Provides gentle ambient social presence without demanding conversation."
        }
    ],
    "mood": [
        {
            "title": "Behavioral Activation & Micro-Movement",
            "category": "Mood Support",
            "duration": "10 minutes",
            "duration_minutes": 10,
            "steps": "Choose one small, low-effort positive action (e.g. stepping outside into daylight, gentle stretching, or making a warm cup of herbal tea) and engage with it fully.",
            "benefit": "Gently breaks cognitive inertia and stimulates natural dopamine without overwhelming your emotional energy."
        },
        {
            "title": "Mindful Self-Compassion Break",
            "category": "Emotional Wellbeing",
            "duration": "5 minutes",
            "duration_minutes": 5,
            "steps": "Place a hand gently over your chest, acknowledge that difficult feelings are a normal part of life, and offer yourself words of patience and kindness.",
            "benefit": "Calms inner self-criticism and soothes emotional fatigue."
        },
        {
            "title": "Trusted Human Check-In",
            "category": "Supportive Care",
            "duration": "10 minutes",
            "duration_minutes": 10,
            "steps": "Share one honest sentence about how your week has been with a trusted friend, mentor, or counselor.",
            "benefit": "Reduces emotional carrying load through safe human support."
        }
    ],
    "academic": [
        {
            "title": "Single-Block 20-Minute Focus Sprint",
            "category": "Academic Stress",
            "duration": "20 minutes",
            "duration_minutes": 20,
            "steps": "Pick just one small sub-topic, set a 20-minute timer, and take a 5-minute stretch break afterward without checking scores.",
            "benefit": "Turns overwhelming syllabus pressure into one manageable starting step."
        }
    ],
    "general": [
        {
            "title": "Deep Breathing & Body Reset",
            "category": "Daily Relaxation",
            "duration": "3 minutes",
            "duration_minutes": 3,
            "steps": "Practice slow nasal breathing for 3 minutes to settle your mind and reset physical tension.",
            "benefit": "Promotes parasympathetic balance and mental clarity."
        },
        {
            "title": "Reflective Gratitude Journaling",
            "category": "Emotional Wellbeing",
            "duration": "5 minutes",
            "duration_minutes": 5,
            "steps": "Write down 3 specific things that brought you comfort, peace, or relief today, no matter how small.",
            "benefit": "Balances the brain's natural negativity bias."
        },
        {
            "title": "Mindful Walking Observation",
            "category": "Mindfulness",
            "duration": "10 minutes",
            "duration_minutes": 10,
            "steps": "Take a short walk and pay gentle attention to your physical surroundings: notice 3 distinct colors and ambient sounds.",
            "benefit": "Grounds awareness in immediate reality and interrupts rumination."
        }
    ]
}

WELLBEING_INTENT_KEYWORDS = {
    "anxiety", "anxious", "panic", "fear", "racing", "grounding", "phobia", "nervous", "worry", "worries",
    "stress", "stressed", "stressful", "overwhelm", "overwhelmed", "burnout", "pressure", "exam", "exams",
    "test", "tests", "syllabus", "finals", "grades",
    "sleep", "insomnia", "sleepless", "bedtime", "awake", "nightmare", "tired", "exhausted", "fatigue",
    "lonely", "loneliness", "isolated", "isolation", "disconnect", "alone",
    "sad", "sadness", "depressed", "depression", "hopeless", "unmotivated", "crying", "grief", "miserable",
    "routine", "coping", "mindful", "mindfulness", "meditation", "calm", "relax", "relaxation", "breathing",
    "mental health", "therapy", "wellbeing", "emotions", "distress",
    # Malayalam, Hindi, Manglish, Hinglish wellbeing triggers
    "ഉത്കണ്ഠ", "വിഷമം", "ഉറക്ക", "ഉറങ്ങ", "സമ്മർദ്ദം", "പരീക്ഷ", "ഒറ്റപ്പെടൽ", "ഭയം", "മനസ്സ്",
    "तनाव", "चिंता", "नींद", "अकेलापन", "परीक्षा", "परेशान", "उदास", "घबराहट", "थकान",
    "vishamam", "urakkam", "urangunnilla", "pareeksha", "ottappedal", "pedi", "manassu", "tension",
    "neend", "ghabrahat", "udaas", "akela", "pareshan", "thakawat", "padhai",
}

def generate_recommendations(
    distress_level: Optional[str] = None,
    current_checkin: Optional[Dict[str, Any]] = None,
    journal_text: Optional[str] = None,
    messages: Optional[List[Dict[str, str]]] = None,
    exclude_titles: Optional[set] = None,
    max_duration_minutes: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generates structured exercise recommendations and retrieves RAG educational context.
    Strictly avoids polluting general, technical, academic, or casual questions with unrelated
    mental health exercises or knowledge base snippets.
    """
    last_user_msg = ""
    if messages:
        last_user_msg = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")

    is_casual_chat = False
    has_wellbeing_intent = False

    if last_user_msg:
        lowered = last_user_msg.lower().strip("?!.,")
        casual_greetings = [
            "hi", "hello", "hey", "good morning", "good evening", "how are you",
            "bored", "what's up", "hey there", "good afternoon", "what can i do when i feel bored"
        ]
        if any(lowered == g or lowered.startswith(g + " ") for g in casual_greetings) and len(lowered.split()) <= 4:
            is_casual_chat = True

        tokens = set(lowered.split())
        has_wellbeing_intent = any(k in lowered for k in WELLBEING_INTENT_KEYWORDS)

    # Determine RAG search query based on context type
    if messages:
        # Chat mode: ONLY query RAG if the user's query expresses actual wellbeing/mental-health intent
        # General, factual, coding, scientific, or casual queries must never pull clinical RAG snippets
        if has_wellbeing_intent and not is_casual_chat and last_user_msg:
            search_query = last_user_msg[:250].strip()
        else:
            search_query = ""
    elif journal_text:
        # Journal reflection mode
        search_query = journal_text[:250].strip()
    elif current_checkin:
        # Check-in assessment mode: construct targeted query from active check-in distress indicators
        query_parts = []
        if current_checkin.get("anxiety", 0) >= 6:
            query_parts.append("anxiety management calming breath panic")
        if current_checkin.get("stress", 0) >= 6:
            query_parts.append("stress reduction progressive muscle relaxation")
        if current_checkin.get("sleep_quality", 10) <= 4:
            query_parts.append("sleep hygiene insomnia wind down bedtime")
        if current_checkin.get("isolation_score", 0) >= 6:
            query_parts.append("social connection overcoming loneliness isolation")
        if current_checkin.get("mood", 10) <= 4:
            query_parts.append("emotional regulation depression behavioral activation")
        search_query = " ".join(query_parts).strip()
    else:
        search_query = ""

    # Query RAG if a substantive query exists
    rag_snippets = []
    if search_query and not is_casual_chat:
        try:
            from services.speech import translate_wellbeing_query_for_rag
            bridged_query = translate_wellbeing_query_for_rag(search_query)
        except Exception:
            bridged_query = search_query
        raw_snippets = rag_service.query(bridged_query, n_results=3)
        # Quality relevance filter: keep snippets with high relevance and topical overlap
        q_words = set(w for w in bridged_query.lower().split() if len(w) > 3)
        for s in raw_snippets:
            rel = s.get("relevance_score", 0.0)
            s_text = s.get("text", "").lower()
            s_words = set(w for w in s_text.split() if len(w) > 3)
            overlap = len(q_words.intersection(s_words))
            # Include snippet only if semantically close AND shares topical vocabulary
            if rel >= 0.55 and (overlap > 0 or rel >= 0.75):
                rag_snippets.append(s)

    # Select targeted exercises
    exercises = []
    if messages:
        # In chat mode: ONLY match exercises if the user has an active wellbeing concern
        if last_user_msg and has_wellbeing_intent:
            lum = last_user_msg.lower()
            if any(w in lum for w in ["anxious", "anxiety", "panic", "grounding", "fear", "racing", "ഉത്കണ്ഠ", "ഭയം", "चिंता", "घबराहट", "pedi", "ghabrahat"]):
                exercises.extend(WELLBEING_EXERCISES["anxiety"])
            if any(w in lum for w in ["stress", "overwhelm", "pressure", "burnout", "routine", "സമ്മർദ്ദം", "तनाव", "परेशान", "tension"]):
                exercises.extend(WELLBEING_EXERCISES["stress"])
            if any(w in lum for w in ["exam", "test", "syllabus", "study", "പരീക്ഷ", "परीक्षा", "pareeksha", "padhai"]):
                exercises.extend(WELLBEING_EXERCISES["academic"])
            if any(w in lum for w in ["sleep", "insomnia", "bedtime", "awake", "tonight", "rest", "ഉറക്ക", "ഉറങ്ങ", "नींद", "urakkam", "urangunnilla", "neend"]):
                exercises.extend(WELLBEING_EXERCISES["sleep"])
            if any(w in lum for w in ["lonely", "loneliness", "isolated", "disconnect", "alone", "ഒറ്റപ്പെടൽ", "अकेला", "ottappedal", "akela"]):
                exercises.extend(WELLBEING_EXERCISES["isolation"])
            if any(w in lum for w in ["sad", "depressed", "hopeless", "unmotivated", "വിഷമം", "उदास", "vishamam", "udaas"]):
                exercises.extend(WELLBEING_EXERCISES["mood"])
        # For general, casual, or non-mental-health chat, keep exercises EMPTY
    else:
        # Checkin assessment or journal mode: support with exercises
        if current_checkin:
            if current_checkin.get("anxiety", 0) >= 6:
                exercises.extend(WELLBEING_EXERCISES["anxiety"])
            if current_checkin.get("stress", 0) >= 6:
                exercises.extend(WELLBEING_EXERCISES["stress"])
            if current_checkin.get("sleep_quality", 10) <= 4:
                exercises.extend(WELLBEING_EXERCISES["sleep"])
            if current_checkin.get("isolation_score", 0) >= 6:
                exercises.extend(WELLBEING_EXERCISES["isolation"])
            if current_checkin.get("mood", 10) <= 4:
                exercises.extend(WELLBEING_EXERCISES["mood"])

        if not exercises:
            exercises.extend(WELLBEING_EXERCISES["general"])

    # Deduplicate by title and filter out already-tried / disliked / over-duration items
    seen = set()
    excluded = {t.lower() for t in (exclude_titles or set())}
    unique_exercises = []
    for ex in exercises:
        title_l = ex["title"].lower()
        if ex["title"] in seen or title_l in excluded:
            continue
        if max_duration_minutes and ex.get("duration_minutes") and ex["duration_minutes"] > max_duration_minutes:
            continue
        seen.add(ex["title"])
        unique_exercises.append(ex)

    return unique_exercises[:3], rag_snippets

def recommendation_agent_node(state: AgentState) -> Dict[str, Any]:
    """LangGraph node function for Agent 6: Recommendation Agent."""
    distress_level = state.get("distress_level")
    checkin = state.get("current_checkin")
    journal_text = state.get("journal_text")
    messages = state.get("messages", [])
    exclude_titles = set()
    user_id = state.get("user_id")
    if user_id:
        try:
            from flask import has_app_context
            if has_app_context():
                from models.planning import ActivityFeedback, PlanActivity, WellbeingPlan
                fbs = (
                    ActivityFeedback.query
                    .join(PlanActivity, ActivityFeedback.activity_id == PlanActivity.id)
                    .join(WellbeingPlan, PlanActivity.plan_id == WellbeingPlan.id)
                    .filter(WellbeingPlan.user_id == user_id, ActivityFeedback.feedback_type.in_(["not_helpful", "too_difficult", "irrelevant", "already_tried"]))
                    .all()
                )
                for fb in fbs:
                    if fb.activity and fb.activity.title:
                        exclude_titles.add(fb.activity.title)
        except Exception:
            pass

    exercises, rag_context = generate_recommendations(
        distress_level, checkin, journal_text, messages, exclude_titles=exclude_titles
    )
    return {
        "recommendations": exercises,
        "rag_context": rag_context
    }
