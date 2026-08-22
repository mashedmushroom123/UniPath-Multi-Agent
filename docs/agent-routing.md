# Agent 路由

## 三个 Agent

- Planning Agent：背景评估、申请策略、材料清单、时间线和信息澄清，也是低置信度默认处理者。
- School Selection Agent：学校/项目研究、项目比较和申请要求；缺少可靠资料时明确说明不能确认。
- Writing Agent：PS、CV 和推荐信材料的结构与表达；不得虚构用户经历。

## 主辅路由

系统先识别一个或多个细粒度意图，再产生结构化路由：

```json
{
  "primary_agent": "school",
  "supporting_agents": ["writing"],
  "routing_reason": "问题同时包含项目比较和个人陈述建议",
  "routing_confidence": 0.92
}
```

主要映射：背景评估、时间线、奖学金通用规划进入 `planning`；选校、项目比较、申请要求进入 `school`；文书审阅、PS、CV 进入 `writing`。问候和不确定问题由 Planning Agent 澄清。签证等高风险问题提示以政府和学校官方渠道为准。

路由置信度不是录取概率，也不是回答真实性分数。它只表示“当前问题应交给哪个 Agent”的判断强度。
