"""LangGraph workflow orchestrating intent understanding, tool calling, and RAG synthesis."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agents.prompts import AGENT_SYSTEM_PROMPT
from app.agents.state import AgentState

MAX_AGENT_STEPS = 8


def build_agent_workflow(
    llm: Any,
    tools: list[BaseTool],
    system_prompt: str = AGENT_SYSTEM_PROMPT,
):
    """Compile a LangGraph StateGraph that binds tools and executes tool calls iteratively."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            prompt_messages = [SystemMessage(content=system_prompt), *messages]
        else:
            prompt_messages = messages
        response = llm_with_tools.invoke(prompt_messages)
        return {
            "messages": [response],
            "steps": state.get("steps", 0) + 1,
        }

    def should_continue(state: AgentState) -> str:
        if state.get("steps", 0) >= MAX_AGENT_STEPS:
            return END
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None)
        if tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
