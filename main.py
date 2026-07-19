"""
Dino Agent — FastAPI 服务器 (v0.3: 会话隔离与 MCP)
=========================================

修复内容 (v2):
  - 会话级 Agent 隔离 (session_id → Agent 映射 + TTL)
  - 支持前端 API Key / Base URL / Model 透传
  - FastAPI lifespan 事件清理 LLMClient 连接池
  - 修复 iterations 计数器
  - 详细的启动前配置检查

启动方式:
  python main.py
  uvicorn main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.core import Agent, AgentConfig
from agent.llm import LLMError
from agent.mcp_client import MCPClient
from tools.calculator import calculator_tool
from tools.code_exec import code_exec_tool
from tools.file_ops import file_read, file_write, list_files
from tools.web_search import web_search_tool

load_dotenv()

# ─── 日志 ────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("dino_agent")

# ─── FastAPI ─────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理: 启动 / 关闭"""
    logger.info("Dino Agent 启动完成")
    yield
    logger.info("正在关闭 Agent 会话...")
    closed: set[int] = set()
    for state in list(_session_store.values()):
        try:
            closed.update(id(client) for client in state.agent._mcp_clients)
            await state.agent.close()
        except Exception:
            logger.exception("关闭 Agent 失败")
    for clients in list(_mcp_session_store.values()):
        for client in clients:
            if id(client) not in closed:
                try:
                    await client.close()
                except Exception:
                    logger.exception("关闭 MCP 客户端失败")
    _session_store.clear()
    _mcp_session_store.clear()
    logger.info("所有会话已关闭")

app = FastAPI(
    title="Dino Agent API",
    description="简易 AI Agent 框架 — 教学级 ReAct 实现 (Dino Agent)",
    version="0.3.0",
    lifespan=lifespan,
)

# ─── Provider 预设 ─────────────────────────────────

PROVIDER_PRESETS = {
    "agnes-ai": {
        "name": "Agnes AI",
        "base_url": "https://apihub.agnes-ai.com/v1",
        "models": [
            "agnes-2.0-flash",
            "agnes-1.5-flash",
            "agnes-video-v2.0",
            "agnes-image-2.1-flash",
            "agnes-image-2.0-flash",
        ],
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o3-mini", "o4-mini"],
    },
    "opencode-go": {
        "name": "OpenCode Go",
        "base_url": "https://opencode.ai/zen/go/v1",
        "models": [
            "deepseek-v4-pro",
            "deepseek-v4-flash",
            "kimi-k3",
            "kimi-k2.7-code",
            "kimi-k2.6",
            "glm-5.2",
            "glm-5.1",
            "grok-4.5",
            "mimo-v2.5",
            "mimo-v2.5-pro",
        ],
        "note": "以上为 OpenAI 兼容模型。MiniMax/Qwen 系列使用 /v1/messages 协议，暂不支持。",
    },
}

# ─── 默认配置 ────────────────────────────────────

DEFAULT_CONFIG = {
    "provider": os.getenv("LLM_PROVIDER", "agnes-ai"),
    "api_key": os.getenv("OPENAI_API_KEY", ""),
    "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
    "max_iterations": int(os.getenv("MAX_ITERATIONS", "10")),
    "temperature": float(os.getenv("TEMPERATURE", "0.7")),
    "search_engine": "firecrawl",
    "admin_token": os.getenv("DINO_AGENT_ADMIN_TOKEN", ""),
    "allow_custom_base_url": os.getenv("ALLOW_CUSTOM_BASE_URL", "false").lower() == "true",
    # ─── MCP 配置 ───
    "mcp_enabled": os.getenv("MCP_ENABLED", "false").lower() == "true",
    "mcp_servers": os.getenv(
        "MCP_SERVERS",
        "[]",
    ),
}

# ─── 会话管理（解决全局单例并发问题）────────────

@dataclass
class SessionState:
    agent: Agent
    last_access: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_session_store: OrderedDict[str, SessionState] = OrderedDict()
_SESSION_TTL = 3600  # 1 小时
MAX_SESSIONS = 100
_session_store_lock = asyncio.Lock()

# MCP 会话管理: session_id -> list[MCPClient]
_mcp_session_store: dict[str, list[MCPClient]] = {}


def _require_admin_token(token: str | None) -> None:
    configured = DEFAULT_CONFIG.get("admin_token", "")
    if not configured:
        raise HTTPException(status_code=403, detail="MCP 管理接口未配置 DINO_AGENT_ADMIN_TOKEN")
    if token != configured:
        raise HTTPException(status_code=401, detail="无效的 MCP 管理令牌")


def _validate_base_url(base_url: str) -> None:
    if not base_url:
        return
    if DEFAULT_CONFIG.get("allow_custom_base_url"):
        return
    allowed = {preset["base_url"] for preset in PROVIDER_PRESETS.values()}
    allowed.add(DEFAULT_CONFIG["base_url"])
    parsed = urlparse(base_url)
    is_local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if base_url not in allowed and not is_local:
        raise HTTPException(status_code=400, detail="该 Base URL 未被允许")


def _resolve_provider_defaults(provider: str = "") -> tuple[str, str]:
    """根据 provider 返回默认的 base_url 和 model"""
    p = provider or DEFAULT_CONFIG["provider"]
    if p and p in PROVIDER_PRESETS:
        preset = PROVIDER_PRESETS[p]
        return preset["base_url"], preset["models"][0]
    return DEFAULT_CONFIG["base_url"], DEFAULT_CONFIG["model"]


def _get_mcp_server_configs() -> list[dict[str, Any]]:
    """读取并校验 MCP server 配置，供初始化和只读状态接口复用。"""
    raw_config = DEFAULT_CONFIG.get("mcp_servers", "[]")
    try:
        servers_config = json.loads(raw_config) if isinstance(raw_config, str) else raw_config
    except (json.JSONDecodeError, TypeError):
        logger.warning("MCP_SERVERS 配置不是有效 JSON，按空列表处理")
        return []
    if not isinstance(servers_config, list):
        logger.warning("MCP_SERVERS 必须是 JSON 数组，按空列表处理")
        return []
    return [server for server in servers_config if isinstance(server, dict)]


async def _init_mcp_clients(session_id: str):
    """
    为指定会话初始化 MCP 客户端。
    如果 MCP 未启用或配置为空，则跳过。
    """
    if not DEFAULT_CONFIG.get("mcp_enabled"):
        return

    mcp_clients = []
    for server_cfg in _get_mcp_server_configs():
        server_name = str(server_cfg.get("name", "unknown"))
        command = server_cfg.get("command")
        if not command:
            logger.warning(f"MCP 服务器 [{server_name}] 缺少 command 配置，跳过")
            continue

        try:
            if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
                raise ValueError("command 必须是字符串数组")
            client = MCPClient(server_name=server_name, command=command)
            await client.connect()
            await client.list_tools()
            mcp_clients.append(client)
            logger.info(f"MCP 服务器 [{server_name}] 初始化成功")
        except Exception as e:
            logger.error(f"MCP 服务器 [{server_name}] 初始化失败: {e}")

    old_clients = _mcp_session_store.pop(session_id, [])
    state = _session_store.get(session_id)
    if state is not None:
        for client in old_clients:
            state.agent.unregister_mcp_tools(client)
    for client in old_clients:
        await client.close()
    if mcp_clients:
        _mcp_session_store[session_id] = mcp_clients
        logger.info(f"会话 {session_id} 已连接 {len(mcp_clients)} 个 MCP 服务器")


def _create_agent(api_key: str = "", base_url: str = "", model: str = "", provider: str = "", 
                  session_id: str = "", register_mcp: bool = False) -> Agent:
    """工厂函数: 创建并配置一个 Agent 实例"""
    default_base_url, default_model = _resolve_provider_defaults(provider)
    config = AgentConfig(
        api_key=api_key or DEFAULT_CONFIG["api_key"],
        base_url=base_url or default_base_url,
        model=model or default_model,
        max_iterations=DEFAULT_CONFIG["max_iterations"],
        temperature=DEFAULT_CONFIG["temperature"],
    )
    agent = Agent(config)
    agent.register_tool(web_search_tool)
    agent.register_tool(file_read)
    agent.register_tool(file_write)
    agent.register_tool(list_files)
    agent.register_tool(code_exec_tool)
    agent.register_tool(calculator_tool)
    
    return agent


async def _get_or_create_agent(
    session_id: Optional[str],
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    provider: str = "",
    register_mcp: bool = False,
) -> Agent:
    """获取或创建会话级 Agent 实例（带 TTL 过期清理）"""
    now = time.time()
    if not session_id:
        return _create_agent(api_key=api_key, base_url=base_url, model=model, provider=provider)

    async with _session_store_lock:
        for sid, state in list(_session_store.items()):
            if now - state.last_access > _SESSION_TTL:
                _session_store.pop(sid, None)
                await state.agent.close()

        state = _session_store.get(session_id)
        if state is not None:
            state.last_access = now
            _session_store.move_to_end(session_id)
            agent = state.agent
        else:
            while len(_session_store) >= MAX_SESSIONS:
                _, evicted = _session_store.popitem(last=False)
                await evicted.agent.close()
            agent = _create_agent(
                api_key=api_key, base_url=base_url, model=model, provider=provider
            )
            state = SessionState(agent=agent, last_access=now)
            _session_store[session_id] = state
            logger.info("创建新会话: %s (活跃: %d)", session_id, len(_session_store))

    if register_mcp and session_id in _mcp_session_store:
        for client in _mcp_session_store[session_id]:
            await agent.register_mcp_tools(client)
    return agent


# ─── 数据模型 ────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    session_id: Optional[str] = Field(None, description="会话 ID，用于保持对话上下文")
    api_key: Optional[str] = Field(None, description="覆盖服务端 API Key")
    base_url: Optional[str] = Field(None, description="覆盖服务端 Base URL")
    model: Optional[str] = Field(None, description="覆盖服务端模型名称")
    provider: Optional[str] = Field(None, description="LLM Provider (openai / opencode-go)")


class SessionRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class ChatResponse(BaseModel):
    response: str
    iterations: int
    session_id: Optional[str] = None


class ToolInfo(BaseModel):
    name: str
    description: str
    parameters: dict


class MCPConfigUpdate(BaseModel):
    enabled: bool = Field(False, description="是否启用 MCP")
    servers: list[dict[str, Any]] | None = Field(
        None, description="MCP 服务器配置列表，每项包含 name 和 command"
    )


# ─── API 路由 ────────────────────────────────────

@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "version": "0.3.0",
        "provider": DEFAULT_CONFIG["provider"],
        "default_model": DEFAULT_CONFIG["model"],
        "available_tools": [
            "web_search_tool", "file_read", "file_write", "list_files",
            "code_exec_tool", "calculator_tool",
        ],
        "active_sessions": len(_session_store),
        "workspace": str(Path(os.getenv("DINO_AGENT_WORKSPACE", Path.cwd()))),
        "search_engine": DEFAULT_CONFIG.get("search_engine", "firecrawl"),
        # ─── MCP ───
        "mcp_enabled": DEFAULT_CONFIG.get("mcp_enabled", False),
        "mcp_active_connections": len(_mcp_session_store),
    }


@app.get("/api/providers")
async def list_providers():
    """列出所有可用的 Provider 及其预设"""
    result = {}
    for key, preset in PROVIDER_PRESETS.items():
        entry = {"name": preset["name"], "base_url": preset["base_url"], "models": preset["models"]}
        if "note" in preset:
            entry["note"] = preset["note"]
        result[key] = entry
    return {"providers": result, "default": DEFAULT_CONFIG["provider"]}


@app.get("/api/tools")
async def list_tools():
    """列出所有可用工具"""
    temp_agent = _create_agent()
    definitions = temp_agent.tools.get_schemas()
    tools_info = [
        ToolInfo(
            name=d["function"]["name"],
            description=d["function"]["description"],
            parameters=d["function"]["parameters"],
        )
        for d in definitions
    ]
    await temp_agent.close()
    return {"tools": tools_info, "count": len(tools_info)}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """同步对话"""
    if not DEFAULT_CONFIG["api_key"] and not request.api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "未配置 API Key。请在 .env 文件中设置 OPENAI_API_KEY，"
                "或在请求中传入 api_key 字段。"
            ),
        )
    _validate_base_url(request.base_url or "")
    ephemeral = not request.session_id
    try:
        agent = await _get_or_create_agent(
            request.session_id,
            api_key=request.api_key or "",
            base_url=request.base_url or "",
            model=request.model or "",
            provider=request.provider or "",
            register_mcp=True,
        )
        state = _session_store.get(request.session_id) if request.session_id else None
        if state is not None:
            async with state.lock:
                response = await agent.run(request.message)
        else:
            response = await agent.run(request.message)
        return ChatResponse(
            response=response,
            iterations=agent.iterations,
            session_id=request.session_id,
        )
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM 调用失败: {str(e)}") from e
    except Exception as e:
        logger.exception("对话处理失败")
        raise HTTPException(status_code=500, detail=str(e)) from e
    finally:
        if ephemeral and "agent" in locals():
            await agent.close()


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式对话 (SSE)"""
    if not DEFAULT_CONFIG["api_key"] and not request.api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "未配置 API Key。请在 .env 文件中设置 OPENAI_API_KEY，"
                "或在请求中传入 api_key 字段。"
            ),
        )

    _validate_base_url(request.base_url or "")
    agent = await _get_or_create_agent(
        request.session_id,
        api_key=request.api_key or "",
        base_url=request.base_url or "",
        model=request.model or "",
        provider=request.provider or "",
        register_mcp=True,
    )
    state = _session_store.get(request.session_id) if request.session_id else None
    ephemeral = state is None

    async def event_generator():
        try:
            if state is not None:
                async with state.lock:
                    async for chunk in agent.run_stream(request.message):
                        data = json.dumps({"content": chunk}, ensure_ascii=False)
                        yield f"data: {data}\n\n"
            else:
                async for chunk in agent.run_stream(request.message):
                    data = json.dumps({"content": chunk}, ensure_ascii=False)
                    yield f"data: {data}\n\n"
            yield "data: [DONE]\n\n"
        except LLMError as e:
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.exception("流式对话失败")
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
        finally:
            if ephemeral:
                await agent.close()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/memory/clear")
async def clear_memory(request: ChatRequest):
    """清空会话记忆"""
    if request.session_id and request.session_id in _session_store:
        state = _session_store[request.session_id]
        async with state.lock:
            state.agent.memory.clear()
        return {"status": "ok", "message": "对话记忆已清空"}
    return {"status": "ok", "message": "无活跃会话，无需清空"}


# ─── MCP 路由 ──────────────────────────────────────

@app.get("/api/mcp/status")
async def mcp_status(session_id: str | None = None):
    """获取 MCP 全局状态和当前会话可用的 MCP 工具。"""
    # The UI only needs a read-only view, so this endpoint deliberately does
    # not require the admin token used by the mutation endpoints.
    configs = _get_mcp_server_configs()
    session_clients = {
        client.server_name: client
        for client in _mcp_session_store.get(session_id or "", [])
    }
    servers = []
    for config in configs:
        name = str(config.get("name", "unknown"))
        client = session_clients.get(name)
        connected_sessions = sum(
            any(active.server_name == name for active in clients)
            for clients in _mcp_session_store.values()
        )
        servers.append(
            {
                "name": name,
                "status": (
                    "connected"
                    if client is not None
                    else "disabled" if not DEFAULT_CONFIG.get("mcp_enabled") else "configured"
                ),
                "tool_count": len(client.tools) if client is not None else 0,
                "tools": sorted(client.tools) if client is not None else [],
                "connected_sessions": connected_sessions,
            }
        )
    return {
        "enabled": DEFAULT_CONFIG.get("mcp_enabled", False),
        "servers": servers,
        "active_mcp_sessions": len(_mcp_session_store),
    }


@app.post("/api/mcp/connect")
async def connect_mcp(
    request: SessionRequest,
    x_admin_token: str | None = Header(default=None),
):
    """
    为指定会话连接 MCP 服务器。
    需要先启用 MCP 配置。
    """
    _require_admin_token(x_admin_token)
    if not DEFAULT_CONFIG.get("mcp_enabled"):
        raise HTTPException(status_code=400, detail="MCP 未启用。请先通过 /api/mcp/config 启用。")

    session_id = request.session_id
    
    # 初始化 MCP 客户端
    await _init_mcp_clients(session_id)
    
    if session_id not in _mcp_session_store:
        raise HTTPException(status_code=500, detail="MCP 服务器连接失败")

    await _get_or_create_agent(session_id, register_mcp=True)
    
    client_count = len(_mcp_session_store[session_id])
    tools = []
    for client in _mcp_session_store[session_id]:
        tools.extend(client.tools.keys())
    
    return {
        "status": "connected",
        "session_id": session_id,
        "servers_connected": client_count,
        "available_tools": tools,
    }


@app.post("/api/mcp/config")
async def update_mcp_config(
    config: MCPConfigUpdate,
    x_admin_token: str | None = Header(default=None),
):
    """更新 MCP 配置"""
    _require_admin_token(x_admin_token)
    DEFAULT_CONFIG["mcp_enabled"] = config.enabled
    if config.servers is not None:
        for server in config.servers:
            if not isinstance(server, dict) or not isinstance(server.get("command"), list):
                raise HTTPException(status_code=422, detail="MCP server 配置无效")
        DEFAULT_CONFIG["mcp_servers"] = json.dumps(config.servers)

    if not config.enabled:
        for session_id in list(_mcp_session_store):
            await _disconnect_mcp_session(session_id)
    
    return {
        "status": "updated",
        "enabled": DEFAULT_CONFIG["mcp_enabled"],
        "servers": json.loads(DEFAULT_CONFIG.get("mcp_servers", "[]")),
    }


@app.post("/api/mcp/disconnect")
async def disconnect_mcp(
    request: SessionRequest,
    x_admin_token: str | None = Header(default=None),
):
    """断开指定会话的 MCP 连接"""
    _require_admin_token(x_admin_token)
    session_id = request.session_id
    await _disconnect_mcp_session(session_id)
    return {"status": "disconnected", "session_id": session_id}


async def _disconnect_mcp_session(session_id: str) -> None:
    if session_id in _mcp_session_store:
        clients = _mcp_session_store.pop(session_id)
        state = _session_store.get(session_id)
        if state is not None:
            for client in clients:
                state.agent.unregister_mcp_tools(client)
        for client in clients:
            try:
                await client.close()
            except Exception as e:
                logger.error("断开 MCP 连接失败: %s", e)
        logger.info("会话 %s 的 MCP 连接已断开", session_id)


# ─── 静态文件 ────────────────────────────────────

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = static_dir / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse("<h1>Dino Agent</h1><p>Web UI 尚未配置</p>")


# ─── 启动 ────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")

    api_configured = bool(DEFAULT_CONFIG["api_key"])
    status = "✅ 已配置" if api_configured else "⚠️  未配置（需在 .env 或前端设置）"
    provider_name = PROVIDER_PRESETS.get(DEFAULT_CONFIG["provider"], {}).get(
        "name", DEFAULT_CONFIG["provider"]
    )
    search_status = DEFAULT_CONFIG.get("search_engine", "firecrawl")

    print(f"""
╔══════════════════════════════════════════════════════╗
║             Dino Agent v0.3.0 (会话隔离)             ║
╠══════════════════════════════════════════════════════╣
║  Provider: {provider_name:<46} ║
║  LLM Key:  {status:<44} ║
║  搜索引擎: {search_status:<43} ║
║  模型:    {DEFAULT_CONFIG['model']:<42} ║
║  MCP:     {('✅ 已启用' if DEFAULT_CONFIG.get('mcp_enabled') else '⚠️  未启用'):<42} ║
║  API:     http://{host}:{port:<25} ║
║  UI:      http://{host}:{port}/{' ' * 24} ║
║  文档:    http://{host}:{port}/docs{' ' * 20} ║
║  工作区:  {str(Path(os.getenv('DINO_AGENT_WORKSPACE', Path.cwd()))):<40} ║
╚══════════════════════════════════════════════════════╝
""")

    if not api_configured:
        print("💡 提示: 创建 .env 文件并设置 OPENAI_API_KEY，或在 Web UI 左侧填入 API Key。")
    print()
    
    if DEFAULT_CONFIG.get("mcp_enabled"):
        print("🔌 MCP 已启用！可以通过 /api/mcp/connect 连接 MCP 服务器。\n")

    uvicorn.run("main:app", host=host, port=port, reload=False, log_level="info")
