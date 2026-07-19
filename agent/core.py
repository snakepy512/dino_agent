"""
Agent 核心 —— ReAct 循环 (v2)
=============================

修复内容 (v2):
  - 每轮从 memory 重建 messages（修复 memory 与 messages 不一致）
  - 添加观察结果截断（防止超出上下文窗口）
  - 正确追踪 iteration 计数
  - 工具结果以 "tool" 角色存储（而非 "user"）
"""

from __future__ import annotations

import json
import logging
import re
from typing import AsyncIterator

from .llm import LLMClient
from .mcp_client import MCPClient
from .memory import ConversationMemory
from .prompts import SYSTEM_PROMPT
from .tools import ToolRegistry

logger = logging.getLogger(__name__)

MAX_OBSERVATION_CHARS = 4000  # 工具结果最大字符数


class AgentConfig:
    def __init__(
        self,
        max_iterations: int = 10,
        temperature: float = 0.7,
        model: str = "gpt-4o",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
    ):
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.model = model
        self.api_key = api_key
        self.base_url = base_url


class Agent:
    def __init__(self, config: AgentConfig):
        self.config = config
        self.llm = LLMClient(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            temperature=config.temperature,
        )
        self.memory = ConversationMemory()
        self.tools = ToolRegistry()
        self._last_iterations = 0  # 追踪实际循环次数
        self._mcp_clients: list[MCPClient] = []
        self._mcp_tool_names: dict[int, set[str]] = {}

    def register_tool(self, tool, **kwargs):
        self.tools.register(tool, **kwargs)

    async def register_mcp_tools(self, mcp_client: MCPClient):
        """Register all tools exposed by an MCP client."""
        if mcp_client not in self._mcp_clients:
            self._mcp_clients.append(mcp_client)
        registered = self._mcp_tool_names.setdefault(id(mcp_client), set())
        for tool_name, tool_def in mcp_client.tools.items():
            if tool_name in self.tools.list_tools():
                continue

            async def wrapper(_client=mcp_client, _name=tool_name, **kwargs):
                return await _client.call_tool(_name, kwargs)

            wrapper.__name__ = tool_name
            self.tools.register(
                wrapper,
                name=tool_name,
                description=tool_def.get("description", ""),
                parameters=tool_def.get(
                    "inputSchema",
                    {"type": "object", "properties": {}, "additionalProperties": True},
                ),
            )
            registered.add(tool_name)
        logger.info(
            "Registered MCP client [%s], tools=%d",
            mcp_client.server_name,
            len(self.tools.list_tools()),
        )

    def unregister_mcp_tools(self, mcp_client: MCPClient) -> None:
        for tool_name in self._mcp_tool_names.pop(id(mcp_client), set()):
            self.tools.unregister(tool_name)
        if mcp_client in self._mcp_clients:
            self._mcp_clients.remove(mcp_client)

    @property
    def iterations(self) -> int:
        """返回最近一次 run 使用的循环次数"""
        return self._last_iterations

    # ─── 消息构建 ─────────────────────────────

    def _build_base_messages(self) -> list[dict]:
        """构建包含 system prompt 的基础消息列表"""
        tool_definitions = self.tools.get_definitions()
        tool_desc = json.dumps(tool_definitions, ensure_ascii=False, indent=2)
        system_content = SYSTEM_PROMPT.format(
            tools=tool_desc,
            available_tools=", ".join(t["function"]["name"] for t in tool_definitions),
        )
        return [{"role": "system", "content": system_content}]

    # ─── 工具调用解析 ────────────────────────

    def _parse_tool_call(self, response_text: str) -> dict | None:
        """从 LLM 响应中解析 <tool_call> 标签（文本级协议）"""
        match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", response_text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        return None

    # ─── ReAct 循环 ──────────────────────────

    async def run(self, user_input: str) -> str:
        """同步运行 Agent"""
        full_result = []
        async for chunk in self.run_stream(user_input):
            full_result.append(chunk)
        return "".join(full_result)

    async def run_stream(self, user_input: str) -> AsyncIterator[str]:
        """
        流式运行 Agent —— 实现完整的 ReAct 循环。

        修复 (v2):
          - 每轮从 memory 重新构建 messages（自动裁剪超长历史）
          - 工具返回超过 MAX_OBSERVATION_CHARS 时自动截断
          - 正确记录迭代次数
        """
        self.memory.add_user(user_input)

        for iteration in range(self.config.max_iterations):
            self._last_iterations = iteration + 1

            # 每轮从 memory 重新构建消息列表（保证同步 + 自动裁剪）
            messages = self._build_base_messages()
            history = self.memory.get_recent(n=20)
            messages.extend(history)

            yield f"\n\n🔄 **第 {iteration + 1} 轮思考**\n\n"

            # ─── THINK ────────────────────────
            full_response = ""
            async for token in self.llm.chat_stream(messages):
                full_response += token
                yield token

            # ─── ACT ──────────────────────────
            tool_call = self._parse_tool_call(full_response)

            if tool_call is None:
                # 没有工具调用 → 最终答案
                self.memory.add_assistant(full_response)
                return

            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("arguments", {})

            yield f"\n\n🔧 **调用工具: `{tool_name}`**\n"
            yield f"```json\n{json.dumps(tool_args, ensure_ascii=False, indent=2)}\n```\n\n"

            # ─── OBSERVE ──────────────────────
            try:
                if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                    raise ValueError("工具调用格式无效")
                result = await self.tools.execute(tool_name, tool_args)
                observation = str(result)
            except Exception as e:
                observation = f"工具执行错误: {str(e)}"
                logger.error(f"Tool '{tool_name}' failed: {e}")

            # 截断过长的观察结果
            if len(observation) > MAX_OBSERVATION_CHARS:
                observation = observation[:MAX_OBSERVATION_CHARS] + (
                    f"\n... (结果被截断，共 {len(observation)} 字符)"
                )

            yield f"📋 **工具返回:**\n```\n{observation[:1000]}\n```\n"

            # 存入 memory（工具结果为 tool 角色，让下次请求能正确获取历史）
            self.memory.add_assistant(full_response)
            self.memory.add_tool_result(tool_name, observation)

        # 达到最大循环次数
        yield "\n\n⚠️ **已达到最大循环次数，Agent 停止。**"
        self.memory.add_assistant("⚠️ 已达到最大循环次数，未能完成任务。")

    async def close(self) -> None:
        """Close LLM and all external tool connections owned by this Agent."""
        clients = list(self._mcp_clients)
        self._mcp_clients.clear()
        self._mcp_tool_names.clear()
        for client in clients:
            try:
                await client.close()
            except Exception:
                logger.exception("关闭 MCP 客户端失败")
        await self.llm.close()
