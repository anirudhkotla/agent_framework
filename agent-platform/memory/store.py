import json
from pathlib import Path
from typing import List
from graph.state import Message

# --- Path ---
HISTORY_DIR = Path(__file__).parent.parent / "data" / "history"


# --- Load chat history for an agent ---
def load_history(agent_id: str) -> List[Message]:
    history_file = HISTORY_DIR / f"{agent_id}.json"
    if not history_file.exists():
        return []
    with open(history_file, "r") as f:
        raw = json.load(f)
    return [Message(**m) for m in raw]


# --- Save chat history for an agent ---
def save_history(agent_id: str, history: List[Message]):
    history_file = HISTORY_DIR / f"{agent_id}.json"
    with open(history_file, "w") as f:
        json.dump(
            [m.model_dump() for m in history],
            f,
            indent=2
        )


# --- Append a single message to history ---
def append_message(agent_id: str, role: str, content: str):
    history = load_history(agent_id)
    history.append(Message(role=role, content=content))
    save_history(agent_id, history)


# --- Clear history for an agent ---
def clear_history(agent_id: str):
    save_history(agent_id, [])


# --- Convert history to Mistral message format ---
def history_to_mistral_format(history: List[Message]) -> list:
    return [
        {"role": m.role, "content": m.content}
        for m in history
    ]