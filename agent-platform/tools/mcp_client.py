import os
import shutil
import asyncio
import json
import requests
from typing import Any
from contextlib import AsyncExitStack
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.tools import tool

load_dotenv()

NPX_PATH = shutil.which("npx") or "npx"

FIGMA_KEY = os.getenv("FIGMA_API_KEY", "")
GITHUB_TOKEN = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")
GITHUB_USERNAME = os.getenv("GITHUB_USERNAME", "")
NOTION_API_KEY = os.getenv("NOTION_API_KEY", "")

GITHUB_HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json"
}


# -------------------------------------------
# CUSTOM GITHUB REST TOOLS
# -------------------------------------------
@tool
def github_get_my_profile() -> str:
    """Get the authenticated GitHub user's profile including bio, followers, public repos count."""
    try:
        resp = requests.get("https://api.github.com/user", headers=GITHUB_HEADERS)
        data = resp.json()
        return json.dumps({
            "username": data.get("login"),
            "name": data.get("name"),
            "bio": data.get("bio"),
            "public_repos": data.get("public_repos"),
            "followers": data.get("followers"),
            "following": data.get("following"),
            "created_at": data.get("created_at")
        })
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def github_list_my_repos() -> str:
    """List all repositories belonging to the authenticated GitHub user with language, stars, visibility."""
    try:
        resp = requests.get(
            "https://api.github.com/user/repos?per_page=100&sort=updated",
            headers=GITHUB_HEADERS
        )
        repos = resp.json()
        if isinstance(repos, list):
            return json.dumps([
                {
                    "name": r.get("name"),
                    "language": r.get("language"),
                    "stars": r.get("stargazers_count"),
                    "visibility": r.get("visibility"),
                    "updated_at": r.get("updated_at"),
                    "description": r.get("description"),
                    "url": r.get("html_url")
                }
                for r in repos
            ])
        return json.dumps(repos)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def github_get_repo_details(repo_name: str) -> str:
    """Get detailed info about a specific GitHub repo including language breakdown and recent commits."""
    try:
        base = f"https://api.github.com/repos/{GITHUB_USERNAME}/{repo_name}"
        repo = requests.get(base, headers=GITHUB_HEADERS).json()
        languages = requests.get(f"{base}/languages", headers=GITHUB_HEADERS).json()
        commits = requests.get(f"{base}/commits?per_page=5", headers=GITHUB_HEADERS).json()
        commit_summary = []
        if isinstance(commits, list):
            for c in commits:
                commit_summary.append({
                    "message": c.get("commit", {}).get("message", "")[:80],
                    "date": c.get("commit", {}).get("author", {}).get("date")
                })
        return json.dumps({
            "name": repo.get("name"),
            "description": repo.get("description"),
            "language": repo.get("language"),
            "languages_breakdown": languages,
            "stars": repo.get("stargazers_count"),
            "forks": repo.get("forks_count"),
            "open_issues": repo.get("open_issues_count"),
            "visibility": repo.get("visibility"),
            "recent_commits": commit_summary
        })
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def github_list_my_issues() -> str:
    """List all open issues assigned to or created by the authenticated GitHub user."""
    try:
        resp = requests.get(
            "https://api.github.com/issues?filter=all&state=open&per_page=50",
            headers=GITHUB_HEADERS
        )
        issues = resp.json()
        if isinstance(issues, list):
            return json.dumps([
                {
                    "repo": i.get("repository", {}).get("name", "") if i.get("repository") else "",
                    "title": i.get("title"),
                    "state": i.get("state"),
                    "created_at": i.get("created_at"),
                    "url": i.get("html_url")
                }
                for i in issues
            ])
        return json.dumps(issues)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def github_list_my_prs() -> str:
    """List all open pull requests created by the authenticated GitHub user across all repos."""
    try:
        resp = requests.get(
            f"https://api.github.com/search/issues?q=author:{GITHUB_USERNAME}+type:pr+state:open&per_page=30",
            headers=GITHUB_HEADERS
        )
        data = resp.json()
        items = data.get("items", [])
        return json.dumps([
            {
                "title": p.get("title"),
                "repo": p.get("repository_url", "").split("/")[-1],
                "url": p.get("html_url"),
                "created_at": p.get("created_at"),
                "state": p.get("state")
            }
            for p in items
        ])
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def github_create_issue(repo_name: str, title: str, body: str = "") -> str:
    """Create a new issue in a GitHub repository."""
    try:
        resp = requests.post(
            f"https://api.github.com/repos/{GITHUB_USERNAME}/{repo_name}/issues",
            headers=GITHUB_HEADERS,
            json={"title": title, "body": body}
        )
        data = resp.json()
        return json.dumps({
            "number": data.get("number"),
            "title": data.get("title"),
            "url": data.get("html_url"),
            "state": data.get("state")
        })
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def github_create_repo(name: str, description: str = "", private: bool = False) -> str:
    """Create a new GitHub repository for the authenticated user."""
    try:
        resp = requests.post(
            "https://api.github.com/user/repos",
            headers=GITHUB_HEADERS,
            json={"name": name, "description": description, "private": private}
        )
        data = resp.json()
        return json.dumps({
            "name": data.get("name"),
            "url": data.get("html_url"),
            "visibility": "private" if data.get("private") else "public"
        })
    except Exception as e:
        return f"ERROR: {str(e)}"


CUSTOM_GITHUB_TOOLS = [
    github_get_my_profile,
    github_list_my_repos,
    github_get_repo_details,
    github_list_my_issues,
    github_list_my_prs,
    github_create_issue,
    github_create_repo,
]


# -------------------------------------------
# CUSTOM FIGMA REST TOOLS
# -------------------------------------------
@tool
def figma_get_user_info() -> str:
    """Get the authenticated Figma user's profile information."""
    headers = {"X-Figma-Token": FIGMA_KEY}
    try:
        resp = requests.get("https://api.figma.com/v1/me", headers=headers)
        return json.dumps(resp.json())
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def figma_list_recent_files() -> str:
    """List the most recent Figma files the authenticated user has access to."""
    headers = {"X-Figma-Token": FIGMA_KEY}
    try:
        resp = requests.get("https://api.figma.com/v1/me/files", headers=headers)
        if resp.status_code == 404:
            me = requests.get("https://api.figma.com/v1/me", headers=headers).json()
            return json.dumps({
                "user": me.get("handle", ""),
                "note": "Use figma_get_file with a specific file key"
            })
        return json.dumps(resp.json())
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def figma_list_projects(team_id: str = "") -> str:
    """List Figma projects. Provide team_id to list projects in a team."""
    headers = {"X-Figma-Token": FIGMA_KEY}
    try:
        if team_id:
            resp = requests.get(
                f"https://api.figma.com/v1/teams/{team_id}/projects",
                headers=headers
            )
            return json.dumps(resp.json())
        me = requests.get("https://api.figma.com/v1/me", headers=headers).json()
        return json.dumps({
            "user": me.get("handle", ""),
            "email": me.get("email", ""),
            "note": "Provide team_id to list projects"
        })
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def figma_get_file(file_key: str) -> str:
    """Get detailed information about a specific Figma file by its key."""
    headers = {"X-Figma-Token": FIGMA_KEY}
    try:
        resp = requests.get(
            f"https://api.figma.com/v1/files/{file_key}",
            headers=headers
        )
        data = resp.json()
        return json.dumps({
            "name": data.get("name"),
            "lastModified": data.get("lastModified"),
            "version": data.get("version"),
            "pages": [
                {"name": p["name"], "id": p["id"]}
                for p in data.get("document", {}).get("children", [])
            ]
        })
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def figma_get_team_files(project_id: str) -> str:
    """List all Figma files in a specific project by project_id."""
    headers = {"X-Figma-Token": FIGMA_KEY}
    try:
        resp = requests.get(
            f"https://api.figma.com/v1/projects/{project_id}/files",
            headers=headers
        )
        return json.dumps(resp.json())
    except Exception as e:
        return f"ERROR: {str(e)}"


CUSTOM_FIGMA_TOOLS = [
    figma_get_user_info,
    figma_list_recent_files,
    figma_list_projects,
    figma_get_file,
    figma_get_team_files,
]


# -------------------------------------------
# MCP CONNECTION MANAGER
# -------------------------------------------
class MCPClient:
    def __init__(self):
        self.sessions: dict[str, ClientSession] = {}
        self.tools: dict[str, list] = {}
        self.exit_stack = AsyncExitStack()

    async def connect_server(self, server_name: str, server_config: dict) -> bool:
        try:
            if server_name == "github_rest":
                self.tools["github_rest"] = CUSTOM_GITHUB_TOOLS
                print(f"✅ Connected github_rest (direct API)")
                print(f"   Tools: {[t.name for t in CUSTOM_GITHUB_TOOLS]}")
                return True

            if server_name == "figma_rest":
                self.tools["figma_rest"] = CUSTOM_FIGMA_TOOLS
                print(f"✅ Connected figma_rest (direct API)")
                print(f"   Tools: {[t.name for t in CUSTOM_FIGMA_TOOLS]}")
                return True

            server_params = StdioServerParameters(
                command=server_config["command"],
                args=server_config.get("args", []),
                env=server_config.get("env", {})
            )

            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )

            session = await self.exit_stack.enter_async_context(
                ClientSession(*stdio_transport)
            )

            await session.initialize()
            tools = await load_mcp_tools(session)

            self.sessions[server_name] = session
            self.tools[server_name] = tools

            print(f"✅ Connected to {server_name}")
            print(f"   Tools: {[t.name for t in tools]}")
            return True

        except Exception as e:
            print(f"❌ Failed to connect to {server_name}: {e}")
            return False

    async def disconnect_server(self, server_name: str):
        if server_name in self.sessions:
            del self.sessions[server_name]
        if server_name in self.tools:
            del self.tools[server_name]

    def get_all_tools(self) -> list:
        all_tools = []
        for tool_list in self.tools.values():
            all_tools.extend(tool_list)
        return all_tools

    def get_tool(self, tool_name: str) -> Any:
        for tool_list in self.tools.values():
            for tool in tool_list:
                if tool.name == tool_name:
                    return tool
        return None

    def list_connected(self) -> dict:
        return {
            server: [t.name for t in tools]
            for server, tools in self.tools.items()
        }

    async def disconnect_all(self):
        self.sessions.clear()
        self.tools.clear()
        await self.exit_stack.aclose()


# -------------------------------------------
# PRESET SERVER CONFIGS
# -------------------------------------------
PRESET_SERVERS = {
    "github_rest": {
        "label": "GitHub REST API",
        "command": "",
        "args": [],
        "env_required": ["GITHUB_PERSONAL_ACCESS_TOKEN"],
        "env_map": {
            "GITHUB_PERSONAL_ACCESS_TOKEN": GITHUB_TOKEN
        }
    },
    "figma_rest": {
        "label": "Figma REST API",
        "command": "",
        "args": [],
        "env_required": ["FIGMA_API_KEY"],
        "env_map": {
            "FIGMA_API_KEY": FIGMA_KEY
        }
    },
    "github": {
        "label": "GitHub MCP",
        "command": NPX_PATH,
        "args": ["-y", "@modelcontextprotocol/server-github"],
        "env_required": ["GITHUB_PERSONAL_ACCESS_TOKEN"],
        "env_map": {
            "GITHUB_TOKEN": GITHUB_TOKEN
        }
    },
    "notion": {
        "label": "Notion",
        "command": NPX_PATH,
        "args": ["-y", "@notionhq/notion-mcp-server"],
        "env_required": ["NOTION_API_KEY"],
        "env_map": {
            "OPENAPI_MCP_HEADERS": json.dumps({
                "Authorization": f"Bearer {NOTION_API_KEY}",
                "Notion-Version": "2022-06-28"
            }),
            "NOTION_API_KEY": NOTION_API_KEY
        }
    },
    "jira": {
        "label": "Jira",
        "command": NPX_PATH,
        "args": ["-y", "mcp-server-jira"],
        "env_required": ["JIRA_HOST", "JIRA_EMAIL", "JIRA_API_TOKEN"],
        "env_map": {
            "JIRA_HOST": os.getenv("JIRA_HOST", ""),
            "JIRA_EMAIL": os.getenv("JIRA_EMAIL", ""),
            "JIRA_API_TOKEN": os.getenv("JIRA_API_TOKEN", "")
        }
    },
    "firecrawl": {
    "label": "Firecrawl (Web Scraping)",
    "command": NPX_PATH,
    "args": ["-y", "firecrawl-mcp"],
    "env_required": ["FIRECRAWL_API_KEY"],
    "env_map": {
        "FIRECRAWL_API_KEY": os.getenv("FIRECRAWL_API_KEY", "")
    }
},
    "brave_search": {
        "label": "Web Search (Brave)",
        "command": NPX_PATH,
        "args": ["-y", "@modelcontextprotocol/server-brave-search"],
        "env_required": ["BRAVE_API_KEY"],
        "env_map": {
            "BRAVE_API_KEY": os.getenv("BRAVE_API_KEY", "")
        }
    },
    "gmail": {
        "label": "Gmail",
        "command": NPX_PATH,
        "args": ["-y", "@gptscript-ai/gmail-oauth-mcp"],
        "env_required": ["GMAIL_CLIENT_ID", "GMAIL_CLIENT_SECRET"],
        "env_map": {
            "GMAIL_CLIENT_ID": os.getenv("GMAIL_CLIENT_ID", ""),
            "GMAIL_CLIENT_SECRET": os.getenv("GMAIL_CLIENT_SECRET", "")
        }
    }
}


# -------------------------------------------
# CALL A TOOL
# -------------------------------------------
async def call_tool(
    mcp_client: MCPClient,
    tool_name: str,
    tool_input: dict
) -> Any:
    tool = mcp_client.get_tool(tool_name)
    if not tool:
        return f"Tool '{tool_name}' not found."
    try:
        result = await tool.ainvoke(tool_input)
        return result
    except Exception as e:
        return f"Tool call failed: {str(e)}"


# -------------------------------------------
# SYNC WRAPPERS
# -------------------------------------------
def _run_async(coro):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def connect_server_sync(
    mcp_client: MCPClient,
    server_name: str,
    server_config: dict
) -> bool:
    return _run_async(
        mcp_client.connect_server(server_name, server_config)
    )


def get_all_tools_sync(mcp_client: MCPClient) -> list:
    return mcp_client.get_all_tools()


def disconnect_all_sync(mcp_client: MCPClient):
    _run_async(mcp_client.disconnect_all())