# UniPath 院校资料审核区

- `pending_review/`：结构和来源域名可预检查，但尚未由用户人工确认，禁止导入。
- `reviewed/`：仅放入已完成审核并填写审核记录的资料，允许显式导入。
- `rejected/`：过期、来源不可靠或与官网冲突的资料，禁止导入。

应用启动时不会扫描或自动导入这些目录。导入只能运行：

```bash
python scripts/import_admission_docs.py                 # 默认 dry-run
python scripts/import_admission_docs.py --apply         # 只读取 reviewed/
```

## 支持的审核方式

`review_method` 可为 `manual`、`automated_official_source_validation` 或仅用于兼容历史记录的 `legacy_unspecified`。自动官方来源校验必须同时通过来源、intake、正文和 metadata 检查，并使用 `automated_official_source_validation` 作为 reviewer；这不代表人工逐份审核。

通过审核后，将记录设为 `approved`，使用 ISO 日期填写 `reviewed_at`，再运行校验和 dry-run。

域名校验只能证明 URL 使用了配置的学校域名，不能证明页面内容一定正确。
