# RAG Pipeline

```mermaid
flowchart LR
    O["学校官方页面"] --> V["自动来源与内容一致性校验"]
    V --> D["Document + metadata"]
    D --> H["content_hash / business_key 去重"]
    H --> C["Chunking"]
    C --> DB["ChromaDB admission_knowledge"]
    Q["用户查询"] --> N["中英文别名和主题规范化"]
    N --> B{"范围检查"}
    B -->|支持| F["学校/项目/intake/type 硬过滤"]
    B -->|不支持| X["insufficient / 拒答"]
    F --> S["cosine similarity"]
    S --> T["阈值、重排与可信度治理"]
    T --> A["注入 Agent 上下文"]
    A --> R["回答 + source tracing"]
```

每份资料包含标题、学校、项目、国家、学位、intake、资料类型、来源 URL、来源类型、核验日期和语言。文档修改时先按稳定 `document_id` 定位旧 chunks，再重新分块；缓存随写入失效。

具体学校事实必须来自注入上下文。系统不会把 2026 资料表述为其他年份，不会用其他学校替代未知学校，也不会用课程信息替代学费、截止日期、奖学金或签证资料。没有有效结果时 `knowledge_used=false`，来源数组为空。

当前阈值 `0.30` 是对受控数据集做出的取舍，不能直接当作扩充数据后的生产阈值。
