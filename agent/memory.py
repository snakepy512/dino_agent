from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class MemoryManager:
    """对话记忆管理（底层存储）。"""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._history: list[dict[str, Any]] = []

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        """添加一轮对话到记忆。"""
        self._history.append({
            "role": "user",
            "content": user_message,
        })
        self._history.append({
            "role": "assistant",
            "content": assistant_message,
        })

        # 保持最大轮数
        if len(self._history) > self.max_turns * 2:
            self._history = self._history[-self.max_turns * 2:]

    def add_message(self, role: str, content: str) -> None:
        """添加单条消息到记忆。"""
        self._history.append({
            "role": role,
            "content": content,
        })

        # 保持最大轮数
        if len(self._history) > self.max_turns * 2:
            self._history = self._history[-self.max_turns * 2:]

    def get_history(self) -> list[dict[str, Any]]:
        """获取完整对话历史。"""
        return list(self._history)

    def clear(self) -> None:
        """清空记忆。"""
        self._history.clear()

    @property
    def turn_count(self) -> int:
        """获取对话轮数。"""
        return len(self._history) // 2

    def __repr__(self) -> str:
        return f"MemoryManager(turns={self.turn_count})"


class ConversationMemory:
    """对话记忆管理器（高层 API，兼容 core.py 接口）。

    内部委托给 MemoryManager，提供 add_user / add_assistant / add_tool_result
    等方法供 Agent 核心逻辑调用。
    """

    def __init__(self, max_turns: int = 20) -> None:
        self._store = MemoryManager(max_turns=max_turns)

    def add_user(self, message: str) -> None:
        """添加用户消息。"""
        self._store.add_message("user", message)

    def add_assistant(self, message: str) -> None:
        """添加助手回复。"""
        self._store.add_message("assistant", message)

    def add_tool_result(self, tool_name: str, observation: str) -> None:
        """添加工具执行结果。

        The text protocol does not produce a native OpenAI tool_call_id, so an
        assistant message is used for provider compatibility.
        """
        content = f"[Tool result: {tool_name}] {observation}"
        self._store.add_message("assistant", content)

    def remove_last(self) -> None:
        """Remove the most recent message, used after a cancelled request."""
        if self._store._history:
            self._store._history.pop()

    def get_recent(self, n: int = 20) -> list[dict[str, Any]]:
        """获取最近 N 条消息。"""
        history = self._store.get_history()
        return history[-n:] if n > 0 else history

    def get_full_history(self) -> list[dict[str, Any]]:
        """获取完整历史。"""
        return self._store.get_history()

    def clear(self) -> None:
        """清空记忆。"""
        self._store.clear()

    @property
    def turn_count(self) -> int:
        return self._store.turn_count

    def __repr__(self) -> str:
        return f"ConversationMemory(turns={self.turn_count})"
