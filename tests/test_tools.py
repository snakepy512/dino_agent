import httpx
import pytest

from agent.tools import ToolRegistry
from tools.calculator import Calculator
from tools.code_exec import CodeExecutor
from tools.web_search import WebSearchTool


@pytest.mark.asyncio
async def test_registry_supports_sync_and_async_tools():
    registry = ToolRegistry()

    def add_one(value: int) -> int:
        return value + 1

    async def add_two(value: int) -> int:
        return value + 2

    registry.register(add_one)
    registry.register(add_two)
    assert await registry.execute("add_one", {"value": 1}) == 2
    assert await registry.execute("add_two", value=1) == 3
    assert registry.get_schema("add_one")["function"]["parameters"]["properties"]["value"] == {
        "type": "integer"
    }


def test_calculator_is_python_314_compatible_and_rejects_attribute_access():
    calculator = Calculator()
    assert calculator.evaluate("1 + 2 * 3") == "7"
    assert "不允许的节点类型" in calculator.evaluate("sqrt.__globals__")
    assert "指数超过限制" in calculator.evaluate("2**10001")


@pytest.mark.asyncio
async def test_code_executor_runs_in_a_child_process():
    result = await CodeExecutor(timeout=2).execute("print(sum(range(1, 6)))")
    assert result["stdout"] == "15\n"
    assert result["returncode"] == 0


@pytest.mark.asyncio
async def test_code_executor_rejects_imports():
    with pytest.raises(ValueError):
        await CodeExecutor().execute("import os")


@pytest.mark.asyncio
async def test_web_search_uses_firecrawl_and_normalizes_results(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, **kwargs):
            calls["timeout"] = kwargs["timeout"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json, headers):
            calls.update(url=url, json=json, headers=headers)
            request = httpx.Request("POST", url)
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "web": [
                            {
                                "title": "Firecrawl",
                                "url": "https://firecrawl.dev",
                                "description": "Search result",
                            }
                        ]
                    },
                },
                request=request,
            )

    monkeypatch.setattr("tools.web_search.httpx.AsyncClient", FakeClient)
    results = await WebSearchTool(api_key="fc-test").search("  firecrawl  ", num=1)

    assert calls["url"] == "https://api.firecrawl.dev/v2/search"
    assert calls["json"] == {"query": "firecrawl", "limit": 1}
    assert calls["headers"]["Authorization"] == "Bearer fc-test"
    assert results == [
        {
            "title": "Firecrawl",
            "link": "https://firecrawl.dev",
            "snippet": "Search result",
        }
    ]
