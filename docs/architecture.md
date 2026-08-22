# 系统架构

UniPath 由 Vue 前端、FastAPI API、Agent Orchestrator、动态 Skills、Redis、ChromaDB、Monitor 和 Evaluator 组成，通过 Docker Compose 在本机运行。

```mermaid
flowchart TB
    V["Vue / Vite"] --> F["FastAPI"]
    F --> I["Intent Recognizer"]
    F --> O["Agent Orchestrator"]
    O --> P["Planning Agent"]
    O --> S["School Selection Agent"]
    O --> W["Writing Agent"]
    O --> K["Dynamic Skills"]
    F --> R["Redis 工作记忆"]
    F --> C["ChromaDB admission_knowledge"]
    F --> L["兼容 Anthropic 协议的 LLM"]
    F --> M["Monitor / Prometheus"]
    F --> E["Evaluator"]
```

请求进入 FastAPI 后先识别意图和实体，再读取工作记忆并决定主/辅 Agent。院校事实问题需先通过范围判断，随后使用 metadata 过滤 ChromaDB。Agent 收到动态 Skill 和可追溯知识上下文后调用 LLM，最终响应包含路由解释、RAG 状态和真实使用来源。

Redis 保存短期会话工作记忆；ChromaDB 的 `admission_knowledge` 保存院校文档 chunks。两者用途不同，不能互相替代。`user_profile` 与 `episodic` 仅保留记忆数据模型，公开仓库不附带任何真实 collection 数据。
