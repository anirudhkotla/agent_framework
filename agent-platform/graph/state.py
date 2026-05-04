from pydantic import BaseModel, Field
from typing import Optional, List, Any
from enum import Enum


class IntentType(str, Enum):
    QUERY = "query"           # user wants information
    ACTION = "action"         # user wants something done via a tool
    FOLLOWUP = "followup"     # user is continuing a previous thread
    UNCLEAR = "unclear"       # agent needs to ask for clarification


class MCPServer(BaseModel):
    name: str
    url: str
    connected: bool = False


class Message(BaseModel):
    role: str                  # "user" or "assistant"
    content: str


class AgentState(BaseModel):
    # --- Identity ---
    agent_id: str
    agent_name: str
    action_prompt: Optional[str] = None

    # --- Current turn ---
    current_message: str = ""
    detected_intent: IntentType = IntentType.UNCLEAR
    extracted_entities: List[str] = Field(default_factory=list)

    # --- Tool state ---
    mcp_servers: List[MCPServer] = Field(default_factory=list)
    tool_results: List[Any] = Field(default_factory=list)
    tool_called: bool = False

    # --- Reasoning ---
    reasoning_output: str = ""

    # --- Response ---
    final_response: str = ""
    error: Optional[str] = None

    # --- History ---
    conversation_history: List[Message] = Field(default_factory=list)