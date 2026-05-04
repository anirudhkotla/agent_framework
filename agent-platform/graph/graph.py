import traceback
from langgraph.graph import StateGraph, END
from graph.state import AgentState, IntentType
from graph.nodes import (
    intent_classifier_node,
    tool_caller_node,
    reasoning_node,
    response_node,
    error_handler_node
)


def should_call_tools(state: AgentState) -> str:
    has_servers = len(state.mcp_servers) > 0
    needs_tool = state.tool_called
    if has_servers and needs_tool:
        return "call_tools"
    return "skip_tools"


def check_for_errors(state: AgentState) -> str:
    if state.error:
        return "handle_error"
    return "respond"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("intent_classifier", intent_classifier_node)
    graph.add_node("tool_caller", tool_caller_node)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("response", response_node)
    graph.add_node("error_handler", error_handler_node)

    graph.set_entry_point("intent_classifier")

    graph.add_conditional_edges(
        "intent_classifier",
        should_call_tools,
        {
            "call_tools": "tool_caller",
            "skip_tools": "reasoning"
        }
    )

    graph.add_edge("tool_caller", "reasoning")

    graph.add_conditional_edges(
        "reasoning",
        check_for_errors,
        {
            "handle_error": "error_handler",
            "respond": "response"
        }
    )

    graph.add_edge("response", END)
    graph.add_edge("error_handler", END)

    return graph.compile()


agent_graph = build_graph()


def run_agent(state: AgentState) -> AgentState:
    try:
        result = agent_graph.invoke(state)
        if isinstance(result, dict):
            return AgentState(**result)
        return result
    except Exception as e:
        print(f"❌ Graph error: {e}")
        traceback.print_exc()
        state.error = str(e)
        return error_handler_node(state)