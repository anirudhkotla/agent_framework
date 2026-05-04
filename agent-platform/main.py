import streamlit as st
from dotenv import load_dotenv
from agents.registry import (
    load_agents,
    create_agent,
    delete_agent,
    update_action_prompt,
    add_mcp_server,
    remove_mcp_server
)
from memory.store import load_history, clear_history
from graph.state import AgentState, MCPServer
from graph.graph import run_agent
from tools.mcp_client import (
    MCPClient,
    PRESET_SERVERS,
    connect_server_sync,
    disconnect_all_sync
)

load_dotenv()

st.set_page_config(
    page_title="Agent Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #1a1a1a; color: #e0e0e0; }

    [data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #2a2a2a;
    }

    .user-message {
        background-color: #2a2a2a;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        color: #e0e0e0;
    }

    .assistant-message {
        background-color: #1e2a1e;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 8px 0;
        max-width: 80%;
        color: #e0e0e0;
        border-left: 3px solid #4a9e4a;
    }

    .stTextInput input, .stTextArea textarea {
        background-color: #2a2a2a;
        color: #e0e0e0;
        border: 1px solid #3a3a3a;
        border-radius: 8px;
    }

    .stButton button {
        background-color: #2a2a2a;
        color: #e0e0e0;
        border: 1px solid #3a3a3a;
        border-radius: 8px;
        width: 100%;
    }

    .stButton button:hover {
        background-color: #3a3a3a;
        border-color: #4a9e4a;
    }

    .agent-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #4a9e4a;
        padding: 8px 0;
    }

    .mcp-badge {
        display: inline-block;
        background-color: #1e3a1e;
        color: #4a9e4a;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.75rem;
        margin: 2px;
        border: 1px solid #4a9e4a;
    }

    hr { border-color: #2a2a2a; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# -------------------------------------------
# SESSION STATE INIT
# -------------------------------------------
if "active_agent_id" not in st.session_state:
    st.session_state.active_agent_id = None

if "mcp_clients" not in st.session_state:
    st.session_state.mcp_clients = {}

if "show_new_agent_form" not in st.session_state:
    st.session_state.show_new_agent_form = False

if "pending_message" not in st.session_state:
    st.session_state.pending_message = None

if "servers_initialized" not in st.session_state:
    st.session_state.servers_initialized = False


# -------------------------------------------
# AUTO RECONNECT ON STARTUP
# Reconnects all saved MCP servers for all
# agents when the app loads fresh
# -------------------------------------------
def auto_reconnect_servers():
    if st.session_state.servers_initialized:
        return

    agents = load_agents()
    if not agents:
        st.session_state.servers_initialized = True
        return

    for agent_id, agent in agents.items():
        if not agent.mcp_servers:
            continue

        mcp_client = get_mcp_client(agent_id)

        for server in agent.mcp_servers:
            server_key = server["name"]

            if server_key not in PRESET_SERVERS:
                continue

            preset = PRESET_SERVERS[server_key]
            config = {
                "command": preset["command"],
                "args": preset["args"],
                "env": preset["env_map"]
            }

            print(f"🔄 Auto-connecting {preset['label']} for agent {agent.agent_name}...")
            success = connect_server_sync(mcp_client, server_key, config)

            if success:
                print(f"✅ Auto-connected {preset['label']}")
            else:
                print(f"❌ Failed to auto-connect {preset['label']}")

    st.session_state.servers_initialized = True


# -------------------------------------------
# HELPERS
# -------------------------------------------
def get_active_agent():
    if not st.session_state.active_agent_id:
        return None
    agents = load_agents()
    return agents.get(st.session_state.active_agent_id)


def get_mcp_client(agent_id: str) -> MCPClient:
    if agent_id not in st.session_state.mcp_clients:
        st.session_state.mcp_clients[agent_id] = MCPClient()
    return st.session_state.mcp_clients[agent_id]


def check_env_credentials(server_key: str) -> bool:
    preset = PRESET_SERVERS[server_key]
    for required_key in preset["env_required"]:
        value = preset["env_map"].get(required_key, "")
        if not value or value.strip() == "":
            return False
    return True


def process_message(agent, user_input: str):
    mcp_servers = [
        MCPServer(
            name=s["name"],
            url=s.get("url", ""),
            connected=True
        )
        for s in agent.mcp_servers
    ]

    state = AgentState(
        agent_id=agent.agent_id,
        agent_name=agent.agent_name,
        action_prompt=agent.action_prompt,
        current_message=user_input.strip(),
        mcp_servers=mcp_servers,
        conversation_history=load_history(agent.agent_id)
    )

    result = run_agent(state)
    return result.final_response


# -------------------------------------------
# SIDEBAR
# -------------------------------------------
with st.sidebar:
    st.markdown("## 🤖 Agent Platform")
    st.markdown("---")

    agents = load_agents()

    if agents:
        st.markdown("### Your Agents")
        for agent_id, agent in agents.items():
            is_active = agent_id == st.session_state.active_agent_id
            label = f"{'▶ ' if is_active else ''}{agent.agent_name}"
            if st.button(label, key=f"switch_{agent_id}"):
                st.session_state.active_agent_id = agent_id
                st.session_state.pending_message = None
                st.rerun()
    else:
        st.markdown("*No agents yet. Create one below.*")

    st.markdown("---")

    if st.button("＋ New Agent"):
        st.session_state.show_new_agent_form = (
            not st.session_state.show_new_agent_form
        )

    if st.session_state.show_new_agent_form:
        with st.form("new_agent_form"):
            new_name = st.text_input(
                "Agent Name",
                placeholder="e.g. HR Assistant"
            )
            new_prompt = st.text_area(
                "Action Prompt (optional)",
                placeholder="e.g. You are an HR assistant..."
            )
            submitted = st.form_submit_button("Create")
            if submitted and new_name.strip():
                agent = create_agent(new_name.strip(), new_prompt.strip())
                st.session_state.active_agent_id = agent.agent_id
                st.session_state.show_new_agent_form = False
                st.rerun()

    active_agent = get_active_agent()
    if active_agent:
        st.markdown("---")
        st.markdown(f"### ⚙️ {active_agent.agent_name}")

        with st.expander("Edit Action Prompt"):
            updated_prompt = st.text_area(
                "Action Prompt",
                value=active_agent.action_prompt,
                key="action_prompt_editor"
            )
            if st.button("Save Prompt"):
                update_action_prompt(
                    active_agent.agent_id,
                    updated_prompt
                )
                st.success("Saved.")
                st.rerun()

        with st.expander("MCP Servers"):
            if active_agent.mcp_servers:
                st.markdown("**Connected:**")
                for server in active_agent.mcp_servers:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(
                            f'<span class="mcp-badge">⚡ {server["name"]}</span>',
                            unsafe_allow_html=True
                        )
                    with col2:
                        if st.button("✕", key=f"remove_{server['name']}"):
                            remove_mcp_server(
                                active_agent.agent_id,
                                server["name"]
                            )
                            st.rerun()
            else:
                st.markdown("*No servers connected.*")

            st.markdown("---")
            st.markdown("**Add Server:**")

            for server_key, preset in PRESET_SERVERS.items():
                already_connected = any(
                    s["name"] == server_key
                    for s in active_agent.mcp_servers
                )
                if already_connected:
                    continue

                has_creds = check_env_credentials(server_key)
                status = '✅' if has_creds else '❌ missing .env credentials'

                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown(f"**{preset['label']}** {status}")
                with col2:
                    if has_creds:
                        if st.button("Connect", key=f"connect_{server_key}"):
                            config = {
                                "command": preset["command"],
                                "args": preset["args"],
                                "env": preset["env_map"]
                            }
                            mcp_client = get_mcp_client(active_agent.agent_id)
                            with st.spinner(
                                f"Connecting {preset['label']}..."
                            ):
                                success = connect_server_sync(
                                    mcp_client,
                                    server_key,
                                    config
                                )
                            if success:
                                add_mcp_server(
                                    active_agent.agent_id,
                                    server_key,
                                    preset["label"]
                                )
                                st.success("Connected!")
                                st.rerun()
                            else:
                                st.error(
                                    "Failed. Check terminal for details."
                                )

        st.markdown("---")
        if st.button("🗑 Clear Chat History"):
            clear_history(active_agent.agent_id)
            st.session_state.pending_message = None
            st.rerun()

        if st.button("❌ Delete Agent"):
            delete_agent(active_agent.agent_id)
            st.session_state.active_agent_id = None
            st.session_state.pending_message = None
            st.rerun()


# -------------------------------------------
# MAIN CHAT AREA
# -------------------------------------------
active_agent = get_active_agent()

if not active_agent:
    st.markdown("""
    <div style="text-align:center; margin-top: 20vh; color: #555;">
        <h2>🤖 Agent Platform</h2>
        <p>Create an agent from the sidebar to get started.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    # process pending message first
    if st.session_state.pending_message:
        user_input = st.session_state.pending_message
        st.session_state.pending_message = None

        with st.spinner("Thinking..."):
            process_message(active_agent, user_input)

        st.rerun()

    # header
    mcp_badges = "".join([
        f'<span class="mcp-badge">⚡ {s["name"]}</span>'
        for s in active_agent.mcp_servers
    ])
    st.markdown(
        f'<div class="agent-header">💬 {active_agent.agent_name}'
        f'&nbsp;&nbsp;{mcp_badges}</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    # chat history
    history = load_history(active_agent.agent_id)

    if not history:
        st.markdown(
            '<div style="text-align:center; color:#555; margin-top:40px;">'
            'Send a message to start the conversation.'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        for message in history:
            if message.role == "user":
                st.markdown(
                    f'<div class="user-message">👤 {message.content}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="assistant-message">🤖 {message.content}</div>',
                    unsafe_allow_html=True
                )

    st.markdown("<div style='height: 80px'></div>", unsafe_allow_html=True)

    # chat input
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            "Message",
            placeholder=f"Message {active_agent.agent_name}...",
            label_visibility="collapsed",
            key="chat_input"
        )
    with col2:
        send = st.button("Send ➤", use_container_width=True)

    if send and user_input.strip():
        st.session_state.pending_message = user_input.strip()
        st.rerun()