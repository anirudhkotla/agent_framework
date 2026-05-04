import os
import json
import asyncio
import threading
import traceback
from mistralai import Mistral
from dotenv import load_dotenv
from graph.state import AgentState, IntentType, Message
from config.prompts import build_full_prompt
from memory.store import history_to_mistral_format, append_message

load_dotenv()

client = Mistral(api_key=os.getenv("MISTRAL_API_KEY", ""))
MODEL = "mistral-small-latest"
MAX_TOOL_ROUNDS = 5


# -------------------------------------------
# HELPERS
# -------------------------------------------
def execute_tool(mcp_client, tool_name: str, tool_input: dict) -> str:
    tool = mcp_client.get_tool(tool_name)
    if not tool:
        available = [t.name for t in mcp_client.get_all_tools()]
        return f"ERROR: Tool '{tool_name}' not found. Available: {available}"

    result_container = [None]
    error_container = [None]

    def run_tool():
        try:
            result_container[0] = tool.invoke(tool_input)
        except Exception as e:
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result_container[0] = loop.run_until_complete(
                    tool.ainvoke(tool_input)
                )
                loop.close()
                asyncio.set_event_loop(None)
            except Exception as e2:
                error_container[0] = str(e2)

    thread = threading.Thread(target=run_tool)
    thread.start()
    thread.join(timeout=30)

    if thread.is_alive():
        return f"ERROR: Tool '{tool_name}' timed out after 30 seconds."
    if error_container[0]:
        return f"ERROR calling {tool_name}: {error_container[0]}"
    return str(result_container[0])


# -------------------------------------------
# NODE 1: Intent Classifier
# -------------------------------------------
def intent_classifier_node(state: AgentState) -> AgentState:
    has_servers = len(state.mcp_servers) > 0

    purely_conversational = [
        "hello", "hi", "hey", "thanks", "thank you",
        "who are you", "what are you", "help", "ok", "okay"
    ]
    msg_lower = state.current_message.lower().strip()
    is_conversational = any(msg_lower == p for p in purely_conversational)

    if has_servers and not is_conversational:
        state.detected_intent = IntentType.QUERY
        state.extracted_entities = []
        state.tool_called = True
        print(f"🔧 Tools will be used for: {state.current_message[:60]}")
        return state

    state.detected_intent = IntentType.QUERY
    state.tool_called = False
    return state


# -------------------------------------------
# NODE 2: Agentic Tool Caller
# -------------------------------------------
def tool_caller_node(state: AgentState) -> AgentState:
    import streamlit as st
    from tools.mcp_client import MCPClient, PRESET_SERVERS, connect_server_sync
    from agents.registry import get_agent

    if "mcp_clients" not in st.session_state:
        st.session_state.mcp_clients = {}

    mcp_client = st.session_state.mcp_clients.get(state.agent_id)

    if not mcp_client or not mcp_client.get_all_tools():
        print("🔄 No live MCP client — reconnecting from saved config...")

        agent = get_agent(state.agent_id)
        if not agent or not agent.mcp_servers:
            print("❌ No servers saved for this agent")
            state.tool_called = False
            state.tool_results = []
            return state

        mcp_client = MCPClient()

        for server in agent.mcp_servers:
            server_key = server["name"]
            if server_key not in PRESET_SERVERS:
                print(f"⚠️  Unknown server key: {server_key}")
                continue

            preset = PRESET_SERVERS[server_key]
            config = {
                "command": preset["command"],
                "args": preset["args"],
                "env": preset["env_map"]
            }

            print(f"🔌 Connecting {preset['label']}...")
            success = connect_server_sync(mcp_client, server_key, config)
            if success:
                print(f"✅ Connected {preset['label']}")
            else:
                print(f"❌ Failed {preset['label']}")

        st.session_state.mcp_clients[state.agent_id] = mcp_client

    all_tools = mcp_client.get_all_tools()

    if not all_tools:
        print("❌ No tools loaded after reconnect")
        state.tool_called = False
        state.tool_results = []
        return state

    print(f"\n🛠️  Available tools ({len(all_tools)}):")
    for t in all_tools:
        desc = getattr(t, 'description', 'no description')
        print(f"   - {t.name}: {desc[:80]}")

    tool_schema = [
        {
            "name": t.name,
            "description": getattr(t, 'description', 'no description')
        }
        for t in all_tools
    ]
    tool_list_str = json.dumps(tool_schema, indent=2)

    accumulated_results = []
    round_context = ""

    for round_num in range(MAX_TOOL_ROUNDS):
        print(f"\n🔄 Tool round {round_num + 1}/{MAX_TOOL_ROUNDS}")

        planner_prompt = f"""
You are an AI agent with access to external tools.
Complete the user's request by calling the right tools.

Available tools:
{tool_list_str}

User request: "{state.current_message}"

Previous results:
{round_context if round_context else "None yet"}

Return ONLY one of these JSON formats:

To call a tool:
{{"action": "call_tool", "tool_name": "exact_name", "tool_input": {{}}, "reasoning": "why"}}

When done:
{{"action": "done", "reasoning": "why done"}}

STRICT RULES:
- Return ONLY valid JSON, no explanation, no markdown
- For firecrawl_scrape use only: {{"url": "https://example.com"}}
- For firecrawl_search use only: {{"query": "search term", "limit": 5}}
- For firecrawl_crawl use only: {{"url": "https://example.com", "limit": 5}}
- Never add extra parameters like "sources", "formats", "options" unless you are 100% sure they exist
- If a tool errors, try a simpler input or different tool
- If a tool times out, mark as done and work with what you have
- Only call tools when you need real live data
- Say done when you have enough information to answer
"""

        try:
            plan_response = client.chat.complete(
                model=MODEL,
                messages=[{"role": "user", "content": planner_prompt}]
            )

            raw = plan_response.choices[0].message.content.strip()

            if "```" in raw:
                parts = raw.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("json"):
                        part = part[4:].strip()
                    if part.startswith("{"):
                        raw = part
                        break
            raw = raw.strip()

            print(f"   Plan: {raw[:300]}")

            plan = json.loads(raw)
            action = plan.get("action", "done")
            reasoning = plan.get("reasoning", "")

            print(f"   Action: {action} — {reasoning[:100]}")

            if action == "done":
                print("   ✅ Agent decided it has enough data")
                break

            if action == "call_tool":
                tool_name = plan.get("tool_name")
                tool_input = plan.get("tool_input", {})

                if not tool_name:
                    print("   ⚠️  No tool name in plan")
                    break

                print(f"   📡 Calling: {tool_name}")
                print(f"   Input: {str(tool_input)[:200]}")

                result = execute_tool(mcp_client, tool_name, tool_input)
                print(f"   Result preview: {str(result)[:400]}")

                if "timed out" in result:
                    print("   ⏱️  Tool timed out — stopping tool loop")
                    accumulated_results.append(
                        f"[{tool_name}]: Timed out — no result available"
                    )
                    break

                entry = (
                    f"[{tool_name}]\n"
                    f"Input: {json.dumps(tool_input)}\n"
                    f"Result: {result}"
                )
                accumulated_results.append(entry)
                round_context += f"\n\n{entry}"

            else:
                print(f"   ⚠️  Unknown action: {action}")
                break

        except json.JSONDecodeError as e:
            print(f"   ❌ JSON parse error: {e}")
            print(f"   Raw was: {raw[:300]}")
            break
        except Exception as e:
            print(f"   ❌ Round error: {e}")
            traceback.print_exc()
            break

    if accumulated_results:
        state.tool_called = True
        state.tool_results = accumulated_results
        print(f"\n✅ Completed {len(accumulated_results)} tool calls")
    else:
        state.tool_called = False
        state.tool_results = []
        print("⚠️  No tool results accumulated")

    return state


# -------------------------------------------
# NODE 3: Reasoning Node
# -------------------------------------------
def reasoning_node(state: AgentState) -> AgentState:
    system_prompt = build_full_prompt(state.action_prompt)
    history = history_to_mistral_format(state.conversation_history)

    tool_context = ""
    if state.tool_called and state.tool_results:
        tool_context = (
            "\n\n--- LIVE DATA FROM TOOLS ---\n" +
            "\n\n".join(state.tool_results) +
            "\n--- END OF TOOL DATA ---\n\n"
            "INSTRUCTIONS:\n"
            "1. Answer directly using the data above\n"
            "2. Never say you cannot access external systems\n"
            "3. Never ask the user to fetch data themselves\n"
            "4. For write/modify operations confirm what was done\n"
            "5. Be specific — use actual names, numbers, IDs from the data\n"
            "6. If tool data is incomplete, say what was found and what is missing\n"
        )

    messages = [
        {"role": "system", "content": system_prompt}
    ] + history + [
        {
            "role": "user",
            "content": state.current_message + tool_context
        }
    ]

    try:
        response = client.chat.complete(
            model=MODEL,
            messages=messages
        )
        state.reasoning_output = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ Reasoning error: {e}")
        traceback.print_exc()
        state.error = str(e)

    return state


# -------------------------------------------
# NODE 4: Response Node
# -------------------------------------------
def response_node(state: AgentState) -> AgentState:
    if state.error:
        state.final_response = (
            f"Something went wrong: {state.error}. Please try again."
        )
    else:
        state.final_response = state.reasoning_output

    append_message(state.agent_id, "user", state.current_message)
    append_message(state.agent_id, "assistant", state.final_response)

    state.conversation_history.append(
        Message(role="user", content=state.current_message)
    )
    state.conversation_history.append(
        Message(role="assistant", content=state.final_response)
    )
    return state


# -------------------------------------------
# NODE 5: Error Handler
# -------------------------------------------
def error_handler_node(state: AgentState) -> AgentState:
    print(f"❌ Error handler triggered. Error: {state.error}")
    state.final_response = (
        "I ran into an unexpected issue processing your request. "
        "Please try rephrasing or try again in a moment."
    )
    append_message(state.agent_id, "user", state.current_message)
    append_message(state.agent_id, "assistant", state.final_response)
    return state