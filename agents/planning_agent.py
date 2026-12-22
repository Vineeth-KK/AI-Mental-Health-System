# agents/planning_agent.py
"""Agent 8: Adaptive Planning Agent.
Coordinates structured, consent-gated, non-clinical wellbeing action plan generation
within the CareAI 2.0 LangGraph multi-agent workflow.
"""

from typing import Dict, Any
from flask import has_app_context
from agents.state import AgentState


def planning_agent_node(state: AgentState) -> Dict[str, Any]:
    """LangGraph node for generating a bounded, validated wellbeing action plan."""
    user_id = state.get("user_id")
    req = state.get("planning_request") or {}
    goal = req.get("goal") or "Build steady daily calm and restorative rest"
    period = req.get("period") or "daily"
    max_minutes = int(req.get("max_minutes", 15))
    limitations = req.get("limitations") or []
    preferred_categories = req.get("preferred_categories") or []

    if not user_id or not has_app_context():
        return {
            "wellbeing_plan": {
                "goal": goal,
                "period": period,
                "status": "preview",
                "activities": [],
                "explanation": {"limitations": "Requires authenticated user context to persist plan."},
            }
        }

    from services.planning import generate_or_adapt_plan
    executed = list(state.get("completed_agents") or []) + ["Adaptive Planning Agent"]
    plan = generate_or_adapt_plan(
        user_id=user_id,
        goal=goal,
        period=period,
        max_minutes=max_minutes,
        limitations=limitations,
        preferred_categories=preferred_categories,
        executed_agents=executed,
    )
    return {"wellbeing_plan": plan}
