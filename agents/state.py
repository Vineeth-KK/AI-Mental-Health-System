# agents/state.py
"""Shared AgentState definition for the CareAI 2.0 LangGraph multi-agent system."""

from typing import TypedDict, List, Dict, Any, Optional


class AgentState(TypedDict, total=False):
    # Request & Authenticated Context
    request_id: str
    user_id: int
    user_name: str
    action_type: str  # 'checkin', 'journal', 'chat', 'full_assessment'
    intent: str       # 'greeting', 'emotional_support', 'checkin_analysis', 'journal_reflection',
                      # 'historical_analysis', 'recommendation_request', 'safety_sensitive',
                      # 'prompt_injection', 'general_chat'
    timestamp: str

    # Privacy & Consent Permissions (from Phase 1)
    consent_permissions: Dict[str, bool]

    # Supervisor Routing & Loop Bounds
    selected_agents: List[str]
    completed_agents: List[str]
    skipped_agents: List[str]
    failed_agents: List[str]
    agent_statuses: Dict[str, str]
    max_steps: int
    step_count: int
    parallel_enabled: bool

    # Inputs
    messages: List[Dict[str, str]]
    current_checkin: Optional[Dict[str, Any]]
    historical_checkins: List[Dict[str, Any]]
    journal_text: Optional[str]

    # Specialist Agent Outputs & Phase 3 Memory / Hybrid RAG 2.0
    journal_sentiment: Optional[Dict[str, Any]]
    journal_analysis: Optional[Dict[str, Any]]
    distress_score: Optional[float]
    distress_level: Optional[str]
    distress_breakdown: Optional[Dict[str, Any]]
    ml_classification: Optional[Dict[str, Any]]
    safety_alert: Optional[Dict[str, Any]]
    trend_analysis: Optional[Dict[str, Any]]
    rag_context: Optional[List[Dict[str, Any]]]
    rag_method: Optional[str]
    evidence_references: Optional[List[str]]
    memory_context: Optional[List[Dict[str, Any]]]
    memory_retrieval_status: Optional[str]
    recommendations: Optional[List[Dict[str, Any]]]
    narrative_synthesis: Optional[Dict[str, Any]]
    planning_request: Optional[Dict[str, Any]]
    wellbeing_plan: Optional[Dict[str, Any]]
    preferred_language: Optional[str]
    input_modality: Optional[str]

    # Verification, Guardrails, Telemetry & Final Output
    domain_category: Optional[str]
    domain_topic: Optional[str]
    guardrail_flags: List[str]
    validation_results: Dict[str, Any]
    execution_trace: List[Dict[str, Any]]
    total_duration_ms: float
    ai_metadata: Optional[Dict[str, Any]]
    priority_override: bool
    response: Optional[str]
