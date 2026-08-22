# 评测方法

固定检索评测集共有 63 条查询，保持相同 `top_k`、查询规范化和重排设置，对检索命中、来源准确性和安全拒答分别计数。

| 指标 | 分子 / 分母 | 结果 |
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

评测包含中文、英文、双校比较、未知学校、未知主题、错误 intake，以及物流/退款等 out-of-domain 安全样本。安全样本的正确结果是不使用院校 RAG、不返回其他学校来源。

推荐阈值为 `0.30`：它在当前固定样本中保留有效召回，同时配合 metadata 硬过滤避免跨学校、跨主题和跨 intake 污染。100% 只描述这一固定评测集，不等于全部真实查询准确率，也不证明生产可用。

运行示例：

```bash
cd backend
python -m unittest discover -s tests -p 'test_*.py'
python scripts/evaluate_retrieval.py --help
```

依赖真实 Chroma 服务和已导入资料的集成评测，与使用测试 fixture 的单元测试应分别解读。
