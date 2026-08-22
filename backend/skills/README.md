# UniPath Skills 文档

UniPath 启动时会从环境变量 `UNIPATH_SKILLS_DIR` 读取 Skills，并在匹配用户请求时注入对应 Agent 的 system prompt。

当前内置三类 Skills：

```text
skills/application_planning/SKILL.md  # 申请规划
skills/school_selection/SKILL.md      # 选校研究
skills/document_writing/SKILL.md      # 文书审阅
```

## Skill 文件格式

推荐每个 Skill 使用独立目录，并将主文件命名为 `SKILL.md`：

```text
skills/<skill_name>/SKILL.md
```

文件顶部使用简单 front matter：

```markdown
---
name: UniPath 申请规划规范
description: 背景评估、申请策略、材料清单和时间线
keywords: 背景,均分,GPA,申请,时间线
agents: planning
enabled: true
---
```

字段说明：

- `name`：Skill 展示名称，会出现在注入给模型的 prompt 中。
- `description`：简短说明，方便 `/skills` 接口排查。
- `keywords`：触发关键词，用户消息命中后才注入；多个关键词用英文逗号或中文逗号分隔均可。
- `agents`：适用 Agent，可填 `planning`、`school`、`writing`，多个值用逗号分隔。
- `enabled`：是否启用，支持 `true/false`。

## 编写要求

- 重要规则放在文档前半部分，因为过长内容会按 prompt 预算截断。
- 一类 Skill 只描述一类职责，不要把规划、选校、文书规则混在一个文件里。
- 必须包含“角色定位”“处理流程”“升级条件”“禁止事项”等稳定章节。
- 对用户隐私、密码、验证码、API Key、Token 等敏感信息必须写明禁止收集或禁止公开。
- 对无法保证的事项使用保守措辞，例如“通常”“预计”“需要核验后确认”。
- 对需要学校官方或签证主管部门确认的场景要明确写出升级条件。

## 热加载

修改 Skill 文件后，不需要重启服务，调用：

```bash
curl -X POST http://localhost:8100/skills/reload
```

查看加载结果和解析错误：

```bash
curl http://localhost:8100/skills
```
