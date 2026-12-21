"""Minimal MCP client: launches configured MCP servers over stdio and calls their tools."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "mcp_config" / "servers.json"


class MCPToolError(Exception):
    """The server ran the tool, but the tool reported an error (e.g. unknown city)."""


class MCPServerUnavailable(Exception):
    """The server could not be started, crashed, or did not answer in time."""


@dataclass
class ServerConfig:
    name: str
    command: str
    args: list[str]
    description: str = ""
    timeout_s: float = 25
    retries: int = 1
    cache_ttl_s: float = 0
    env_passthrough: list[str] = field(default_factory=list)

    def params(self) -> StdioServerParameters:
        command = sys.executable if self.command == "${PYTHON}" else self.command
        env = get_default_environment()
        env["PYTHONIOENCODING"] = "utf-8"
        for var in self.env_passthrough + ["HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"]:
            if os.getenv(var):
                env[var] = os.environ[var]
        args = [str(PROJECT_ROOT / a) if a.endswith(".py") else a for a in self.args]
        return StdioServerParameters(command=command, args=args, env=env, cwd=str(PROJECT_ROOT))


def _result_payload(result: Any) -> Any:
    payload = getattr(result, "structured_content", None)
    if payload is not None:
        return payload["result"] if isinstance(payload, dict) and set(payload) == {"result"} else payload
    text = "".join(getattr(c, "text", "") for c in result.content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


class MCPToolbox:
    def __init__(self, config_path: Path = DEFAULT_CONFIG):
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.servers = {name: ServerConfig(name=name, **cfg) for name, cfg in raw["servers"].items()}
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    async def _session_call(self, cfg: ServerConfig, method: str, tool: str = "", args: dict | None = None):
        async with stdio_client(cfg.params()) as (read, write):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), cfg.timeout_s)
                if method == "list_tools":
                    return (await asyncio.wait_for(session.list_tools(), cfg.timeout_s)).tools
                result = await asyncio.wait_for(session.call_tool(tool, args or {}), cfg.timeout_s)
        if result.is_error:
            text = "".join(getattr(c, "text", "") for c in result.content)
            raise MCPToolError(text or f"{tool} failed")
        return _result_payload(result)

    def _run(self, cfg: ServerConfig, method: str, tool: str = "", args: dict | None = None):
        last_error: Exception | None = None
        for _attempt in range(cfg.retries + 1):
            try:
                return asyncio.run(self._session_call(cfg, method, tool, args))
            except MCPToolError:
                raise
            except Exception as exc:
                last_error = exc
        raise MCPServerUnavailable(
            f"MCP server '{cfg.name}' is unavailable ({type(last_error).__name__}: {last_error})"
        ) from last_error

    def call(self, server: str, tool: str, args: dict | None = None) -> tuple[Any, bool]:
        """Call a tool. Returns (payload, served_from_cache)."""
        cfg = self.servers[server]
        key = f"{server}:{tool}:{json.dumps(args or {}, sort_keys=True).lower()}"
        with self._lock:
            hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < cfg.cache_ttl_s:
            return hit[1], True
        payload = self._run(cfg, "call_tool", tool, args)
        if cfg.cache_ttl_s:
            with self._lock:
                self._cache[key] = (time.monotonic(), payload)
        return payload, False

    def list_tools(self, server: str) -> list[str]:
        return [t.name for t in self._run(self.servers[server], "list_tools")]

    def health(self) -> dict[str, dict]:
        status = {}
        for name in self.servers:
            try:
                status[name] = {"ok": True, "tools": self.list_tools(name)}
            except MCPServerUnavailable as exc:
                status[name] = {"ok": False, "error": str(exc)}
        return status

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
