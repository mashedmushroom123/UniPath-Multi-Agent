# UniPath 后端

UniPath 后端是 FastAPI 多 Agent 留学申请服务，保留 Redis 工作记忆、ChromaDB 向量检索、动态 Skills、Prometheus 监控和评测框架。

## 请求链路

`POST /chat` 会依次完成意图识别、实体提取、主辅 Agent 路由、可选的受控 RAG、Agent 回答和记忆更新。核心 Agent 为：

- `planning`：申请规划与默认澄清。
- `school`：选校、项目比较与申请要求。
- `writing`：文书与 CV 审阅。
- `escalation`：高风险问题的专业支持占位。

## 知识库

留学资料只写入和检索服务端 collection `admission_knowledge`。聊天是否使用资料由 `RAG_ENABLED` 控制，并受学校、intake 和资料类型白名单保护。来源字段直接取自 Chroma metadata，模型不能生成来源 URL。

当前 Demo 覆盖范围请调用：

```bash
curl http://localhost:8100/demo/scope
```

资料来自学校官方页面，并经过自动来源、metadata 和内容一致性校验，不代表人工逐条复核。具体要求仍应以学校官网最新页面为准。

## 配置与启动

从样例创建本地配置并自行填写密钥：

```bash
cp .env.example .env
docker compose config
docker compose up -d --build
docker compose ps
```

不要提交 `.env`。常用地址：

- API：<http://localhost:8100>
- Swagger：<http://localhost:8100/docs>
- ChromaDB：<http://localhost:8101>
- Prometheus：<http://localhost:9091>
- Nginx：<http://localhost:8188>

查看状态和日志：

```bash
curl http://localhost:8100/health
curl http://localhost:8100/knowledge/stats
curl http://localhost:8100/skills
docker compose logs -f app
```

安全停止（保留所有 volume）：

```bash
docker compose stop
```

## Skills

运行时从 `UNIPATH_SKILLS_DIR` 加载三个 Skill：

- `skills/application_planning/SKILL.md`
- `skills/school_selection/SKILL.md`
- `skills/document_writing/SKILL.md`

调用 `POST /skills/reload` 可热加载，`GET /skills` 可查看状态。

## 测试

```bash
python -m compileall agents api core evaluation memory mcp scripts
python -m unittest discover -s tests -v
python scripts/evaluate_retrieval.py --help
```

前两条用于语法和回归测试。固定检索评测不会修改知识库；执行正式资料导入前应先使用 dry-run。

## 已知限制

- 跨语言向量召回能力受当前 embedding 模型限制。
- 签证、学费、奖学金、截止日期等未收录主题不会用相似资料替代。
- 暂未实现完整权限、审计和公网部署。
