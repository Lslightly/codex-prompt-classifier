# 按起始时间分析日志

```sh
codex-prompt-classifier --since 2026-11-25
codex-prompt-classifier --since "2026-11-25 09:30" --json out.json
codex-prompt-classifier --since 2026-11-25T09:30:00+08:00
```

`--since` 按每条日志记录的时间戳筛选，包含起始时刻。只填日期时从当天零点开始，省略时区时使用运行环境的本地时区。启用筛选时会跳过缺少有效时间戳的记录，JSON 中的 `codex_usage` 为 `null`，因为 Codex 的官方统计是整段会话的累计值。

## 工具输出截断

CLI 显示带截断标记的工具输出条数、占比和标记明确报告的省略 token 数。`--json` 在每个会话中提供 `truncation`，包含工具输出总条数、截断条数、报告省略量的输出条数，以及这些标记报告的省略 token 总数。每条输出即使有多个标记也只计一次截断。

只有原始大小警告的输出会计入截断条数，省略量记为未知。统计基于日志里可见的标记，无法检测无标记的截断，也无法单独归因到 `tool_output_token_limit` 等某个配置。
