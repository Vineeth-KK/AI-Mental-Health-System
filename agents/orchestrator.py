# agents/orchestrator.py
"""Agent 1: Intelligent Supervisor & Orchestrator Agent.
Central interface to the CareAI 2.0 multi-agent LangGraph workflow. Coordinates dynamic
agent selection, thread-safe parallel analysis, guardrails, and real execution tracing.
"""

import uuid
from typing import Dict, Any, List, Optional
from agents.graph import mental_health_graph
from agents.state import AgentState


class Orchestrator:
    def __init__(self):
        self.graph = mental_health_graph

    def run_workflow(self, initial_state: AgentState) -> AgentState:
        """Executes the coordinated LangGraph workflow."""
        if "request_id" not in initial_state:
            initial_state["request_id"] = str(uuid.uuid4())
        result = self.graph.invoke(initial_state)
        return result

    def handle_checkin(
        self,
        user_id: int,
        user_name: str,
        checkin_data: Dict[str, Any],
        historical_checkins: Optional[List[Dict[str, Any]]] = None
    ) -> AgentState:
        """Processes a daily check-in through Distress, Safety, Monitoring, and Recommendation agents."""
        state: AgentState = {
            "user_id": user_id,
            "user_name": user_name,
            "action_type": "checkin",
            "current_checkin": checkin_data,
            "historical_checkins": historical_checkins or [],
            "messages": [],
            "priority_override": False
        }
        return self.run_workflow(state)

    def handle_journal(
        self,
        user_id: int,
        user_name: str,
        content: str
    ) -> AgentState:
        """Processes a journal entry through Safety, Sentiment, and Recommendation agents."""
        state: AgentState = {
            "user_id": user_id,
            "user_name": user_name,
            "action_type": "journal",
            "journal_text": content,
            "messages": [],
            "priority_override": False
        }
        return self.run_workflow(state)

    def handle_chat(
        self,
        user_id: int,
        user_name: str,
        messages: List[Dict[str, str]],
        current_checkin: Optional[Dict[str, Any]] = None,
        preferred_language: str = "en",
        input_modality: str = "text",
    ) -> AgentState:
        """Processes a chat turn through Safety, RAG Recommendation, and Conversation agents."""
        state: AgentState = {
            "user_id": user_id,
            "user_name": user_name,
            "action_type": "chat",
            "messages": messages,
            "current_checkin": current_checkin,
            "preferred_language": preferred_language,
            "input_modality": input_modality,
            "priority_override": False
        }
        return self.run_workflow(state)

    def handle_narrative_synthesis(self, user_id: int, time_window_days: int = 30) -> Dict[str, Any]:
        """Invokes the Narrative Synthesis Agent to evaluate longitudinal trajectory across multiple sessions."""
        from agents.narrative_agent import synthesize_crisis_narrative
        return synthesize_crisis_narrative(user_id=user_id, time_window_days=time_window_days)

    def handle_wellbeing_plan(
        self,
        user_id: int,
        user_name: str,
        planning_request: Optional[Dict[str, Any]] = None,
    ) -> AgentState:
        """Executes the Adaptive Planning Agent within the guarded LangGraph workflow."""
        state: AgentState = {
            "user_id": user_id,
            "user_name": user_name,
            "action_type": "plan",
            "planning_request": planning_request or {},
            "messages": [],
            "priority_override": False,
        }
        return self.run_workflow(state)

# Singleton orchestrator instance
orchestrator = Orchestrator()
