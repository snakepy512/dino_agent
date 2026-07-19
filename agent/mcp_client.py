from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)


class MCPClient:
    """Small newline-delimited JSON-RPC MCP stdio client."""

    def __init__(
        self,
        server_name: str,
        command: list[str],
        timeout: float = 30.0,
    ) -> None:
        if not command or not all(isinstance(part, str) and part for part in command):
            raise ValueError("MCP command must be a non-empty list of strings")
        self.server_name = server_name
        self.server_command = command
        self.timeout = timeout
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._write_lock = asyncio.Lock()
        self._closed = False
        self._tools: dict[str, dict[str, Any]] = {}

    @property
    def tools(self) -> dict[str, dict[str, Any]]:
        return dict(self._tools)

    async def connect(self) -> None:
        if self._closed:
            raise RuntimeError("Cannot reconnect after close")
        if self._process is not None:
            return

        self._process = await asyncio.create_subprocess_exec(
            *self.server_command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "dino-agent", "version": "0.3.0"},
            },
        )
        await self._send_notification("notifications/initialized", {})

    async def list_tools(self) -> list[dict[str, Any]]:
        response = await self._request("tools/list", {})
        tools = response.get("result", {}).get("tools", [])
        if not isinstance(tools, list):
            raise ValueError(f"MCP server returned invalid tools list: {self.server_name}")
        self._tools = {
            item["name"]: item
            for item in tools
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
        return list(self._tools.values())

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        response = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )
        result = response.get("result", {})
        if response.get("error"):
            raise RuntimeError(response["error"].get("message", "MCP tool call failed"))
        return result

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._process is None:
            raise RuntimeError("MCP client is not connected")
        message_id = str(uuid.uuid4())
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[message_id] = future
        await self._send_message(
            {"jsonrpc": "2.0", "id": message_id, "method": method, "params": params}
        )
        try:
            return await asyncio.wait_for(future, timeout=self.timeout)
        finally:
            self._pending.pop(message_id, None)

    async def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        await self._send_message({"jsonrpc": "2.0", "method": method, "params": params})

    async def _send_message(self, message: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise RuntimeError("MCP process is not writable")
        payload = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            process.stdin.write(payload)
            await process.stdin.drain()

    async def _read_stdout(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            async for raw_line in process.stdout:
                if not raw_line.strip():
                    continue
                try:
                    message = json.loads(raw_line.decode("utf-8"))
                except json.JSONDecodeError:
                    logger.warning("Invalid MCP JSON from %s", self.server_name)
                    continue
                message_id = message.get("id")
                if message_id is None:
                    continue
                future = self._pending.get(str(message_id))
                if future is not None and not future.done():
                    future.set_result(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("MCP stdout reader failed: %s", self.server_name)
        finally:
            error = RuntimeError(f"MCP server exited: {self.server_name}")
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(error)

    async def _read_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        try:
            async for raw_line in process.stderr:
                logger.debug(
                    "MCP[%s] %s",
                    self.server_name,
                    raw_line.decode(errors="replace").rstrip(),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("MCP stderr reader failed: %s", self.server_name)

    async def close(self) -> None:
        if self._closed and self._process is None:
            return
        self._closed = True
        process = self._process
        self._process = None
        for task in (self._reader_task, self._stderr_task):
            if task is not None:
                task.cancel()
        tasks = [task for task in (self._reader_task, self._stderr_task) if task is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for future in self._pending.values():
            if not future.done():
                future.cancel()
        self._pending.clear()
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except (asyncio.TimeoutError, ProcessLookupError):
                process.kill()
                await process.wait()
        self._reader_task = None
        self._stderr_task = None

    def __repr__(self) -> str:
        return f"MCPClient(server_name={self.server_name!r}, tools={list(self._tools)})"
