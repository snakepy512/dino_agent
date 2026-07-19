"""Process-isolated Python execution tool.

This is still intended for local learning. Production deployments should use a
container or a dedicated sandbox service with a separate filesystem and
network policy.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import signal
import sys
import textwrap
import time
from typing import Any

logger = logging.getLogger(__name__)


class CodeExecutor:
    """Run restricted Python code in a separate process."""

    SAFE_BUILTINS = {
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
        "int", "len", "list", "map", "max", "min", "print", "range", "repr",
        "round", "set", "sorted", "str", "sum", "tuple", "zip",
    }
    BLOCKED_BUILTINS = {
        "__import__", "breakpoint", "compile", "eval", "exec", "globals", "input",
        "locals", "open", "vars",
    }

    def __init__(
        self,
        timeout: float = 10.0,
        max_memory_mb: int = 64,
        max_output_chars: int = 4096,
    ) -> None:
        self.timeout = timeout
        self.max_memory_mb = max_memory_mb
        self.max_output_chars = max_output_chars

    async def execute(
        self,
        code: str,
        globals_dict: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute code with a process timeout and bounded output."""
        if globals_dict:
            raise ValueError("不支持注入外部全局变量")
        self._check_code(code)

        encoded_code = base64.b64encode(code.encode("utf-8")).decode("ascii")
        safe_names = repr(sorted(self.SAFE_BUILTINS))
        child_script = textwrap.dedent(
            f"""
            import base64
            import builtins
            try:
                import resource
                resource.setrlimit(
                    resource.RLIMIT_AS,
                    ({self.max_memory_mb} * 1024 * 1024, {self.max_memory_mb} * 1024 * 1024),
                )
            except (ImportError, OSError, ValueError):
                pass
            source = base64.b64decode({encoded_code!r}).decode('utf-8')
            safe_builtins = {{name: getattr(builtins, name) for name in {safe_names}}}
            namespace = {{'__builtins__': safe_builtins, '__name__': '__main__'}}
            exec(compile(source, '<user_code>', 'exec'), namespace)
            """
        )
        start_time = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            "-c",
            child_script,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=self.max_output_chars * 2,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout
            )
        except asyncio.TimeoutError:
            self._terminate_process_group(process)
            await process.wait()
            return {
                "stdout": "",
                "stderr": f"执行超时 (>{self.timeout}s)",
                "returncode": -1,
                "execution_time": self.timeout,
            }

        return {
            "stdout": stdout.decode("utf-8", errors="replace")[: self.max_output_chars],
            "stderr": stderr.decode("utf-8", errors="replace")[: self.max_output_chars],
            "returncode": process.returncode,
            "execution_time": time.monotonic() - start_time,
        }

    def _terminate_process_group(self, process: asyncio.subprocess.Process) -> None:
        if process.pid is None:
            return
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass

    def _check_code(self, code: str) -> None:
        import ast

        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                raise ValueError("代码执行工具不允许导入模块")
            if isinstance(node, ast.Attribute):
                raise ValueError("代码执行工具不允许属性访问")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in self.BLOCKED_BUILTINS:
                    raise ValueError(f"禁止使用函数: {node.func.id}")

    def __repr__(self) -> str:
        return f"CodeExecutor(timeout={self.timeout}, max_memory_mb={self.max_memory_mb})"


async def _code_exec_tool(code: str) -> dict[str, Any]:
    return await CodeExecutor().execute(code)


code_exec_tool = _code_exec_tool
code_exec_tool.__name__ = "code_exec_tool"
code_exec_tool.__doc__ = "在受限的独立进程中执行 Python 代码。"
