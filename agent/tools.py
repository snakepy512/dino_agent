from __future__ import annotations

import asyncio
import inspect
import logging
import types
from enum import Enum
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)


def tool(name: str | None = None, description: str | None = None):
    """Annotate a function before registering it with a ToolRegistry."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func._tool_name = name or func.__name__
        if description:
            func._tool_desc = description
        return func

    return decorator


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python annotation into a valid JSON Schema fragment."""
    if annotation in (inspect.Parameter.empty, Any, None):
        return {}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (Union, types.UnionType):
        non_none = [arg for arg in args if arg is not type(None)]
        schemas = [_annotation_to_schema(arg) for arg in non_none]
        if len(non_none) == 1:
            schema = schemas[0]
            schema["nullable"] = True
            return schema
        return {"anyOf": schemas + [{"type": "null"}]}

    if origin in (list, set, tuple):
        item_schema = _annotation_to_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema or {}}

    if origin is dict:
        value_schema = _annotation_to_schema(args[1]) if len(args) > 1 else {}
        return {"type": "object", "additionalProperties": value_schema or {}}

    if origin is not None:
        # Literal and other typing constructs.
        if str(origin).endswith("Literal"):
            return {"enum": list(args)}
        return {}

    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        return {"type": "string", "enum": [item.value for item in annotation]}

    primitive_types = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array", "items": {}},
        dict: {"type": "object"},
    }
    return primitive_types.get(annotation, {})


def _build_json_schema(
    func: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible function tool definition."""
    signature = inspect.signature(func)
    try:
        type_hints = get_type_hints(func)
    except (NameError, TypeError):
        type_hints = {}

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    for param_name, param in signature.parameters.items():
        if param_name == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        schema = _annotation_to_schema(type_hints.get(param_name, param.annotation))
        if not schema:
            schema = {"type": "string"}
        properties[param_name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    tool_name = name or getattr(func, "_tool_name", None) or func.__name__
    tool_description = (
        description or getattr(func, "_tool_desc", None) or inspect.getdoc(func) or ""
    )
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": tool_description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


class ToolRegistry:
    """Register, describe, and execute sync or async tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., Any]] = {}
        self._schemas: dict[str, dict[str, Any]] = {}

    def register(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Callable[..., Any]:
        if not callable(func):
            raise TypeError("工具必须是可调用对象")
        tool_name = name or getattr(func, "_tool_name", None) or func.__name__
        if tool_name in self._tools:
            raise ValueError(f"工具名称已注册: {tool_name}")
        self._tools[tool_name] = func
        self._schemas[tool_name] = _build_json_schema(
            func, name=tool_name, description=description
        )
        if parameters is not None:
            self._schemas[tool_name]["function"]["parameters"] = parameters
        logger.info("Registered tool: %s", tool_name)
        return func

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self._schemas.pop(name, None)

    def get_schemas(self) -> list[dict[str, Any]]:
        return list(self._schemas.values())

    # Backward-compatible alias used by older Agent code.
    get_definitions = get_schemas

    def get_schema(self, name: str) -> dict[str, Any] | None:
        return self._schemas.get(name)

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute a tool without blocking the event loop."""
        func = self._tools.get(name)
        if func is None:
            raise ValueError(f"Unknown tool: {name}")
        call_arguments = dict(arguments or {})
        call_arguments.update(kwargs)

        if inspect.iscoroutinefunction(func):
            return await func(**call_arguments)

        result = await asyncio.to_thread(func, **call_arguments)
        if inspect.isawaitable(result):
            return await result
        return result

    def list_tools(self) -> list[str]:
        return list(self._tools)

    def __repr__(self) -> str:
        return f"ToolRegistry(tools={self.list_tools()})"
