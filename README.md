# UniPath Multi-Agent

面向留学申请场景的多 Agent 系统：将申请规划、院校研究、文书审阅与可追溯 RAG 组合成一条有边界的问答链路。

> 本项目当前为受控范围的求职展示版 MVP，重点验证 Multi-Agent 编排、RAG 知识治理、来源追溯和范围外拒答链路，不代表覆盖全部院校和项目。

## 业务问题与产品能力

留学申请信息分散、年份敏感且容易跨学校误用。UniPath 将问题识别为细粒度意图，选择主处理 Agent 和辅助 Agent；涉及院校事实时，再通过学校、项目、intake 和资料类型进行硬过滤，并返回真实使用的来源。

- 背景评估、申请策略、材料清单与时间规划
- 选校研究、项目比较、申请要求查询
- PS、CV 与推荐信材料的结构和表达建议
- 复合问题的主/辅 Agent 路由
- 院校资料的来源、适用年份与更新时间追踪
- 未收录学校、年份和主题的安全拒答
- Redis 工作记忆、Monitor、Evaluator 与动态 Skills

## 技术栈

| 层次 | 技术 |
|---|---|
| API | Python、FastAPI、Pydantic |
| LLM | Anthropic 兼容接口，可配置 DeepSeek |
| Agent | 意图识别、实体抽取、主辅路由、动态 Skills |
| RAG | ChromaDB、cosine similarity、metadata filters |
| Memory | Redis 工作记忆；ChromaDB 记忆数据模型 |
| Frontend | Vue 3、Vite |
| Runtime | Docker Compose、Nginx、Prometheus |
| Quality | unittest、固定检索评测集、安全回归测试 |

## Multi-Agent 架构

```mermaid
flowchart LR
    U["用户问题"] --> I["意图识别与实体抽取"]
    I --> M["读取工作记忆"]
    M --> O["Agent Orchestrator"]
    O --> P["Primary Agent"]
    O --> S["Supporting Agents"]
    O --> G{"RAG 范围检查"}
    G -->|支持| R["ChromaDB metadata 过滤与检索"]
    G -->|不支持| B["通用建议或安全拒答"]
    R --> A["来源受控上下文 + 动态 Skill"]
    P --> A
    S --> A
    A --> L["LLM 回答"]
    L --> W["响应、来源、Monitor 与记忆写入"]
```

| Agent | 职责 | Skill | 边界 |
|---|---|---|---|
| Planning Agent | 背景评估、策略、时间线、材料清单、澄清 | `application_planning` | 不承诺录取结果 |
| School Selection Agent | 选校、项目比较、申请要求 | `school_selection` | 不虚构要求，不使用“绝对保底” |
| Writing Agent | PS、CV、推荐信材料和表达 | `document_writing` | 不虚构经历、成绩、奖项或实习 |

路由结果包含 `primary_agent`、`supporting_agents`、`routing_reason` 和 `routing_confidence`。例如“比较两个项目，同时看看 PS 应突出什么”可由 School Selection Agent 主处理、Writing Agent 辅助。

更多细节见 [架构说明](docs/architecture.md)、[Agent 路由](docs/agent-routing.md)和 [RAG 流程](docs/rag-pipeline.md)。

## RAG 知识治理与当前范围

UniPath 的院校检索只指向 `admission_knowledge`。文档采用稳定 ID、内容哈希和业务键去重；检索前执行学校、项目、intake、资料类型硬过滤；回答只返回实际注入上下文的 metadata 来源。

当前样例覆盖 2026 intake、5 所学校的 5 个 Business Analytics 相关硕士项目：Warwick、Manchester、Imperial、UCL 和 Edinburgh。每个项目覆盖项目概览、申请要求、语言要求和课程设置，共 20 份短摘要。

资料来自学校官方页面，并经过自动来源、metadata 和内容一致性校验；这不等同于人工逐条复核。信息可能变化，申请时必须以学校官网最新页面为准。

## 固定评测

推荐最低相似度阈值为 `0.30`。当前固定评测集共 63 条，其中 44 条为应命中查询、19 条为比较或安全边界相关查询；指标按实际适用样本分别计算：

| 指标 | 分子 / 分母 | 当前结果 |
|---|---:|---:|
| Hit Rate@1 | 44 / 44 | 100% |
| Recall@3 | 49 / 49 | 100% |
| MRR | 44 / 44 | 100% |
| Source precision | 51 / 51 | 100% |
| RAG status accuracy | 63 / 63 | 100% |
| Zero-result precision | 17 / 17 | 100% |
| 中文 Recall@3 | 22 / 22 | 100% |
| 英文 Recall@3 | 27 / 27 | 100% |
| 比较问题 Recall@3 | 9 / 9 | 100% |

这些 100% 仅适用于当前固定数据集、查询规范化和受控知识范围，不代表所有真实留学问题或生产环境都能达到 100%。详见 [评测说明](docs/evaluation.md)和脱敏报告 [`backend/data/eval/results/rag_retrieval_v1_report.md`](backend/data/eval/results/rag_retrieval_v1_report.md)。

## 项目结构

```text
backend/       FastAPI、Agent 编排、RAG、Skills、Memory、Monitor 与测试
frontend/      Vue 3 / Vite 本地演示界面
docs/          架构、路由、RAG 和评测说明
sample_data/   不含用户数据的公开结构化示例
```

## 本地运行

需要 Docker Desktop。首次运行前复制配置模板并填写你自己的兼容 LLM API Key：

```bash
git clone <YOUR_REPOSITORY_URL> UniPath-Multi-Agent
cd UniPath-Multi-Agent
cp backend/.env.example backend/.env
# 编辑 backend/.env，只填写你自己的 ANTHROPIC_API_KEY

cd backend
docker compose up -d --build

cd ../frontend
docker compose up -d --build
```

本地入口：

- 前端：<http://localhost:5174>
- Swagger：<http://localhost:8100/docs>
- 健康检查：<http://localhost:8100/health>
- Prometheus：<http://localhost:9091>

停止服务但保留数据：

```bash
cd frontend && docker compose stop
cd ../backend && docker compose stop
```

本仓库不提供公共 LLM 调用额度。使用者如需运行项目，需要自行配置兼容的 LLM API Key。项目不提供公网后端或公共聊天 API，也不会使用维护者的 DeepSeek 额度。

## API 使用示例

启动后可在 <http://localhost:8100/docs> 使用 Swagger，或在本机调用：

```bash
curl -X POST http://localhost:8100/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Warwick项目申请要求是什么？","user_id":"local_demo","conv_id":null}'
```

## Demo 问题

1. `Warwick项目申请要求是什么？`
2. `Manchester项目的语言要求是什么？`
3. `对比Warwick和Manchester的课程设置。`
4. `我是经济学本科，帮我制定2026申请时间规划。`
5. `帮我改进个人陈述结构。`
6. `LSE商业分析硕士2026年的申请要求是什么？`（应提示资料不足）

## Screenshots / Demo

Coming soon. 当前暂不包含项目截图、演示视频或在线 Demo。

## 当前限制与发布边界

- 数据范围仅覆盖 5 个项目、2026 intake 和 4 类资料。
- 中文处理采用确定性别名与主题映射，没有更换多语言 embedding 模型。
- 自动来源核验不能替代人工法律、版权或事实复核。
- 固定评测集有限，LLM 输出仍有随机性。
- 没有完整权限系统、生产级高可用或公网部署。
- 公开样例不包含 embedding、数据库、用户画像、会话、日志或密钥。
- 本仓库未附加开源许可证。若原始购买或第三方代码的公开再分发授权无法确认，应保持仓库私有，或仅发布已确认独立编写/大幅重构的部分、架构说明、测试、截图和示例数据。

## Roadmap

- 补充经人工复核的院校与项目资料。
- 数据扩充后重新评测多语言 embedding 和检索阈值。
- 补充鉴权、限流和审计后，再评估是否适合部署。
- 后续加入真实、脱敏的项目截图。

## 安全说明

本仓库不包含真实 API Key、`.env`、密码、用户申请资料、对话、用户画像、本地 Chroma/Redis 数据、日志或构建产物。`.env.example` 仅提供安全占位符，运行者必须使用自己的密钥。
