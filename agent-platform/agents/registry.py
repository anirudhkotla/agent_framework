import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
from pydantic import BaseModel

# --- Paths ---
DATA_DIR = Path(__file__).parent.parent / "data"
AGENTS_FILE = DATA_DIR / "agents.json"
HISTORY_DIR = DATA_DIR / "history"

# --- Ensure dirs exist ---
DATA_DIR.mkdir(exist_ok=True)
HISTORY_DIR.mkdir(exist_ok=True)


# --- Agent config model ---
class AgentConfig(BaseModel):
    agent_id: str
    agent_name: str
    action_prompt: str = ""
    mcp_servers: list = []
    created_at: str


# --- Load all agents from disk ---
def load_agents() -> dict:
    if not AGENTS_FILE.exists():
        return {}
    with open(AGENTS_FILE, "r") as f:
        raw = json.load(f)
    return {k: AgentConfig(**v) for k, v in raw.items()}


# --- Save all agents to disk ---
def save_agents(agents: dict):
    with open(AGENTS_FILE, "w") as f:
        json.dump(
            {k: v.model_dump() for k, v in agents.items()},
            f,
            indent=2
        )


# --- Create a new agent ---
def create_agent(agent_name: str, action_prompt: str = "") -> AgentConfig:
    agents = load_agents()

    agent = AgentConfig(
        agent_id=str(uuid.uuid4()),
        agent_name=agent_name,
        action_prompt=action_prompt,
        mcp_servers=[],
        created_at=datetime.now().isoformat()
    )

    agents[agent.agent_id] = agent
    save_agents(agents)

    # create empty history file for this agent
    history_file = HISTORY_DIR / f"{agent.agent_id}.json"
    if not history_file.exists():
        with open(history_file, "w") as f:
            json.dump([], f)

    return agent


# --- Get a single agent by ID ---
def get_agent(agent_id: str) -> Optional[AgentConfig]:
    agents = load_agents()
    return agents.get(agent_id)


# --- Update agent action prompt ---
def update_action_prompt(agent_id: str, action_prompt: str):
    agents = load_agents()
    if agent_id in agents:
        agents[agent_id].action_prompt = action_prompt
        save_agents(agents)


# --- Add MCP server to agent ---
def add_mcp_server(agent_id: str, server_name: str, server_url: str):
    agents = load_agents()
    if agent_id in agents:
        agents[agent_id].mcp_servers.append({
            "name": server_name,
            "url": server_url,
            "connected": False
        })
        save_agents(agents)


# --- Remove MCP server from agent ---
def remove_mcp_server(agent_id: str, server_name: str):
    agents = load_agents()
    if agent_id in agents:
        agents[agent_id].mcp_servers = [
            s for s in agents[agent_id].mcp_servers
            if s["name"] != server_name
        ]
        save_agents(agents)


# --- Delete agent entirely ---
def delete_agent(agent_id: str):
    agents = load_agents()
    if agent_id in agents:
        del agents[agent_id]
        save_agents(agents)

        # remove history file
        history_file = HISTORY_DIR / f"{agent_id}.json"
        if history_file.exists():
            history_file.unlink()