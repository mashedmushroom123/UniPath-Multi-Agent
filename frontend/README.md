# UniPath 前端

Vue 3 + Vite 单页前端，用于展示 UniPath 聊天、主辅 Agent 路由、RAG 状态与官方来源。

## 启动

```bash
npm install
npm run dev
```

默认访问 <http://localhost:5174>。开发代理会把 `/api/python` 转发到 <http://localhost:8100>。

生产构建检查：

```bash
npm run build
```

页面固定展示 Demo 支持范围。只有后端返回 `knowledge_used=true` 时才展示来源卡片；范围外问题会显示资料不足提示。
