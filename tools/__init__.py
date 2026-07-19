"""
内置工具集
===========
Dino Agent 自带的工具，展示如何编写和注册工具。
"""

from .calculator import calculator_tool
from .code_exec import code_exec_tool
from .file_ops import file_read, file_write, list_files
from .web_search import web_search_tool

__all__ = [
    "web_search_tool",
    "file_read",
    "file_write",
    "list_files",
    "code_exec_tool",
    "calculator_tool",
]
