"""LangGraph state definition for Portal Agentic AI."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Conversation and execution state passed through the LangGraph workflow."""

    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
