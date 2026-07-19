# Dino Agent

> 🦖 一个用于学习 AI 应用开发的简易 AI Agent 框架 · v0.3.0

Dino Agent 是一个**教学级**的 AI Agent 实现，基于 **FastAPI + ReAct 模式**。
本项目的核心目标是**验证和学习 AI Agent 的开发流程**——展示如何从零构建一个能与 LLM 交互、使用工具、并执行多步推理的智能代理。
它不是生产级产品，而是面向开发者学习 ReAct 模式、工具调用、会话管理等 Agent 核心概念的实践项目。

## v0.3.0 更新 (2026-07-18)

基于独立 eval agent 审查后的全面修复:

| 修复 | 类别 | 说明 |
|------|------|------|
| 会话隔离 | 🔴 并发安全 | session_id 映射 + TTL 刷新 + 单会话锁 |
| AST 安全求值 | 🔴 安全 | calculator.py: eval() → AST 解释执行 |
| 路径沙箱 | 🔴 安全 | file_ops.py: 任意路径 → DINO_AGENT_WORKSPACE 限制 |
| 代码执行隔离 | 🔴 安全 | 独立子进程、超时、输出和内存限制；生产环境仍需容器沙箱 |
| ReAct 循环修复 | 🟡 正确性 | 每轮从 memory 重建 messages，修复状态不一致 |
| 泛型类型解析 | 🟡 正确性 | tools.py: get_origin() 正确解析 list[str] |
| 观察截断 | 🟡 健壮性 | 工具结果 > 4000 字符自动截断 |
| LLMClient 关闭 | 🟡 资源 | Agent 生命周期统一关闭 LLM/MCP 连接 |
| UI Markdown 渲染 | 🟡 体验 | 集成 marked.js，代码块/列表正确显示 |
| 停止按钮 | 🟡 体验 | AbortController 中断流式请求 |
| API 安全 | 🔴 安全 | MCP 管理令牌、默认 localhost、Base URL 校验 |

## MCP 集成

新增 MCP (Model Context Protocol) 支持，允许 Agent 动态连接外部工具服务器:

| 功能 | 说明 |
|------|------|
| MCP 客户端 | `agent/mcp_client.py` — 通过 stdio 协议管理 MCP 服务器 |
| TradingView 集成 | 支持 `@atilaahmettaner/tradingview-mcp` — 40+ 交易分析工具 |
| 动态工具注册 | MCP 工具自动注册到 Agent 工具注册中心 |
| API 路由 | `/api/mcp/status`, `/api/mcp/connect`, `/api/mcp/config`, `/api/mcp/disconnect` |

---

## 核心概念

### ReAct 模式 (Reasoning + Acting)

```
用户问题 → [Think → Act → Observe] × N → 最终答案
              ↑                    |
              └────── 循环 ────────┘
```

- **Think (思考)**: LLM 分析当前状态，决定下一步
- **Act (行动)**: 调用工具（搜索、计算、执行代码...）
- **Observe (观察)**: 分析工具结果，更新理解

---

## 项目演示

Dino Agent 支持多场景的 Agent 推理，以下为实际运行截图：

### 示例一：股票分析报告

输入查询后，Agent 自主搜索、分析数据并生成结构化报告：

![股票分析示例](screenshots/da1.jpeg)

### 示例二：天气信息查询

Agent 通过 Web 搜索获取最新气象信息，整理为表格形式返回：

![天气查询示例](screenshots/da2.jpeg)

---

## 项目结构

```
dino_agent/
├── main.py                 # FastAPI 服务器入口
├── agent/                  # Agent 核心模块
│   ├── core.py             # ReAct 循环引擎
│   ├── llm.py              # LLM API 客户端
│   ├── memory.py           # 对话记忆管理
│   ├── tools.py            # 工具注册中心
│   ├── prompts.py          # 系统提示词
│   └── mcp_client.py       # MCP 客户端 (桥接外部工具)
├── tools/                  # 内置工具集
│   ├── web_search.py       # 网页搜索
│   ├── file_ops.py         # 文件读写
│   ├── code_exec.py        # Python 代码执行
│   └── calculator.py       # 数学计算
├── static/
│   └── index.html          # Web 聊天界面
├── requirements.txt        # 运行时依赖
├── requirements-dev.txt    # 测试与静态检查依赖
├── pyproject.toml          # pytest / ruff 配置
├── tests/                  # 回归测试
└── .env
```

---

## 快速开始

### 1. 克隆/下载代码

```bash
cd dino_agent
```

### 2. 配置 API

```bash
cp .env.example .env
# 编辑 .env，填入你的 API Key 和 Base URL
```

网页搜索固定使用 Firecrawl，另需配置：

```bash
FIRECRAWL_API_KEY=fc-...
# 可选：自托管或兼容接口，默认 https://api.firecrawl.dev/v2/search
# FIRECRAWL_API_URL=https://api.firecrawl.dev/v2/search
```

**支持的 LLM 提供商**（任何兼容 OpenAI API 的服务）:
- OpenAI: `base_url=https://api.openai.com/v1`
- Azure OpenAI: `base_url=https://your-resource.openai.azure.com`
- 本地 vLLM: `base_url=http://localhost:8000/v1`
- Ollama: `base_url=http://localhost:11434/v1`
- DeepSeek / 通义千问 / 智谱 等国内服务

### 3. 安装依赖

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 4. 启动服务

```bash
python main.py
```

访问:
- **Web UI**: http://localhost:8000/
- **API 文档**: http://localhost:8000/docs
- **健康检查**: http://localhost:8000/api/health

---

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | Web 聊天界面 |
| `GET` | `/api/health` | 健康检查 |
| `GET` | `/api/tools` | 列出可用工具 |
| `GET` | `/api/mcp/status?session_id=<id>` | 列出 MCP 服务器及当前会话状态 |
| `POST` | `/api/chat` | 同步对话 |
| `POST` | `/api/chat/stream` | 流式对话 (SSE) |
| `POST` | `/api/memory/clear` | 清空记忆 |

### 流式对话示例

```javascript
const response = await fetch('/api/chat/stream', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ message: '搜索 AI Agent 的最新进展' })
});

const reader = response.body.getReader();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  // 解析 SSE 事件
  const text = new TextDecoder().decode(value);
  console.log(text);
}
```

---

## 学习路径

建议按以下顺序阅读代码：

1. **`agent/tools.py`** — 理解工具系统（装饰器、注册、执行）
2. **`agent/prompts.py`** — 理解系统提示词和 ReAct 格式
3. **`agent/llm.py`** — 理解 LLM 客户端（请求、流式响应）
4. **`agent/memory.py`** — 理解对话记忆管理
5. **`agent/core.py`** — 理解 ReAct 循环（核心！）
6. **`tools/`** — 看具体工具实现
7. **`main.py`** — 理解 FastAPI 服务层
8. **`static/index.html`** — 前端界面

---

## 扩展指南

### 添加自定义工具

```python
from agent.tools import tool

@tool("my_tool", "工具描述——告诉LLM它的用途")
async def my_tool(param1: str, param2: int = 10) -> str:
    """
    LLM 将根据函数签名自动推断参数类型。
    - str → string
    - int → integer
    - float → number
    - bool → boolean
    """
    result = f"处理 {param1}，结果: {param2 * 2}"
    return result

# 在 main.py 中注册
agent.register_tool(my_tool)
```

### 集成 MCP 工具 (如 TradingView)

Dino Agent 支持通过 MCP (Model Context Protocol) 集成外部工具服务器。

#### 1. 配置 MCP 管理令牌

在 `.env` 中配置：

```bash
MCP_ENABLED=false
DINO_AGENT_ADMIN_TOKEN=<随机令牌>
MCP_SERVERS=[]
```

#### 2. 通过 API 连接

```bash
# 启用 MCP（需要 X-Admin-Token）
curl -X POST http://localhost:8000/api/mcp/config \
  -H "Content-Type: application/json" \
  -H "X-Admin-Token: <随机令牌>" \
  -d '{"enabled": true, "servers": [{"name": "tradingview", "command": ["npx", "-y", "@atilaahmettaner/tradingview-mcp"]}]}'

# 连接 MCP 服务器
curl -X POST http://localhost:8000/api/mcp/connect \
  -H "Content-Type: application/json" \
  -H "X-Admin-Token: <随机令牌>" \
  -d '{"session_id": "my-session"}'

# 查看状态
curl http://localhost:8000/api/mcp/status
```

#### 3. 支持的 MCP 服务器

- **tradingview-mcp**: TradingView 市场数据、技术分析、股票筛选器
  - 安装: `pip install tradingview-mcp` 或 `npx -y @atilaahmettaner/tradingview-mcp`
  - 功能: 实时行情、技术指标、回测、情绪分析

---

## 安全警告

⚠️ **此项目仅供学习使用，不可直接用于生产环境！**

- `code_exec` 工具仍应放入独立容器，并配置独立文件系统、网络和资源策略
- `file_ops` 默认限制在 `DINO_AGENT_WORKSPACE`，仍需按部署场景设置最小权限
- MCP 配置接口需要 `DINO_AGENT_ADMIN_TOKEN`，服务默认监听 localhost
- 如要暴露到网络，必须在反向代理或应用层增加用户认证和 HTTPS

## 测试与检查

```bash
uv pip install -r requirements-dev.txt
pytest -q
ruff check .
```

---

## License

MIT — 自由使用、修改和分发。
