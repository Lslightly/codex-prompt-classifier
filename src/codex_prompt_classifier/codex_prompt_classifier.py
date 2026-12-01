#!/usr/bin/env python3
"""codex_prompt_stats.py — 按内容类型统计 Codex 会话日志的 token 分布。

用法:
  python3 codex_prompt_stats.py                          # 扫描 ~/.codex/sessions
  python3 codex_prompt_stats.py PATH [PATH ...]          # 文件/目录, .jsonl 与 .jsonl.zst 均可
  python3 codex_prompt_stats.py --summary-only --top 10
  python3 codex_prompt_stats.py ~/.codex/sessions/2026/11
  python3 codex_prompt_stats.py --since "2026-11-25 09:30"
  python3 codex_prompt_stats.py --json out.json PATH     # 输出 JSON 便于二次处理

分类: system_instructions / developer_instructions / agents_instructions /
      skill_instructions / user_input / user_shell_command / context_injection /
      turn_control / agent_output / reasoning / shell_command / shell_output /
      file_edit / other_tool_call / other_tool_output

依赖(均为可选): tiktoken 精确计数; zstandard 或 zstd CLI 读 .zst 旧日志。
无 tiktoken 时按 chars/4 估算, 无解压库时自动调用系统 zstd 命令。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("o200k_base")
except Exception:
    _ENC = None

try:
    import zstandard as zstd
except Exception:
    zstd = None

SHELL_NAMES = {"shell", "exec", "container.exec", "unified_exec", "local_shell_call"}
TOOL_CALL_TYPES = {"function_call", "custom_tool_call", "local_shell_call"}
TOOL_OUTPUT_TYPES = {"function_call_output", "custom_tool_call_output", "local_shell_call_output"}
TRUNCATION_WARNING = re.compile(
    r'(?:^|\bOutput:\s*|"output"\s*:\s*"|\\n)'
    r'Warning: truncated output \(original token count: [0-9]+\)',
    re.MULTILINE,
)
OMITTED_TOKENS = re.compile(r'(?<!`)(?:…|\.\.\.)([0-9]+) tokens truncated(?:…|\.\.\.)(?!`)')


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text, disallowed_special=()))
    return max(1, len(text) // 4)  # 粗估: 4 字符 ≈ 1 token


def iter_lines(path: Path):
    if path.suffix == ".zst":
        if zstd is not None:
            with open(path, "rb") as fh:
                yield from zstd.ZstdDecompressor(max_window_size=2**31).stream_reader(fh).read().decode(
                    "utf-8", "replace"
                ).splitlines()
        else:
            out = subprocess.run(
                ["zstd", "-dcqf", str(path)], capture_output=True, check=True
            ).stdout.decode("utf-8", "replace")
            yield from out.splitlines()
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            yield from fh


def text_of(obj) -> str:
    """从 message content / output 字段提取纯文本。"""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):  # content parts: [{type:text|input_text|output_text, text:...}]
        parts = []
        for p in obj:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    if isinstance(obj, dict):  # function_call_output: {"output": ...}
        if "output" in obj:
            return text_of(obj["output"])
        return json.dumps(obj, ensure_ascii=False)
    return ""


def cmd_of(arguments) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            return arguments[:200]
    if isinstance(arguments, dict):
        return str(arguments.get("cmd") or arguments.get("command") or "")[:200]
    return ""


def content_kinds(payload: dict) -> set[str]:
    meta = payload.get("internal_chat_message_metadata_passthrough") or {}
    return set(meta.get("content_item_kinds") or [])


def message_category(role: str, kinds: set[str]) -> str:
    """区分真实用户输入和框架注入的上下文/指令。"""
    if role == "user":
        if "user.text" in kinds or not kinds:
            return "user_input"
        if "agents_md.instructions" in kinds:
            return "agents_instructions"
        if "skills.selected_skill_instructions" in kinds:
            return "skill_instructions"
        if "shell.user_command" in kinds:
            return "user_shell_command"
        return "context_injection"
    if role == "developer":
        if "generic.turn_aborted" in kinds:
            return "turn_control"
        return "developer_instructions"
    if role == "system":
        return "system_instructions"
    return "agent_output"


def classify(rec: dict, call_kinds: dict) -> tuple[str, str, int]:
    """返回 (类别, 摘要, token 数)。"""
    ptype = rec.get("type")
    pl = rec.get("payload") or {}
    ptype2 = pl.get("type")

    if ptype == "session_meta":
        instr = pl.get("base_instructions") or pl.get("instructions") or []
        if isinstance(instr, str):
            instr = [instr]
        txt = "\n".join(x for x in instr if isinstance(x, str))
        if not txt:
            return ("", "", 0)
        return ("system_instructions", "session_meta.instructions", count_tokens(txt))

    if ptype != "response_item":
        return ("", "", 0)

    if ptype2 == "message":
        role = pl.get("role", "?")
        txt = text_of(pl.get("content"))
        cat = message_category(role, content_kinds(pl))
        return (cat, txt[:60].replace("\n", " "), count_tokens(txt))

    if ptype2 == "reasoning":
        # 日志中的 reasoning 通常是加密密文, 只能统计体积并提示
        txt = text_of(pl.get("content") or pl.get("summary"))
        summary = "reasoning item (encrypted)" if pl.get("encrypted_content") else "reasoning item"
        return ("reasoning", summary, count_tokens(txt))

    if ptype2 in TOOL_CALL_TYPES:
        name = pl.get("name") or pl.get("tool_name") or "?"
        call_id = pl.get("call_id", "")
        is_shell = name in SHELL_NAMES or "cmd" in str(pl.get("arguments", ""))
        if is_shell:
            call_kinds[call_id] = "shell_output"
            return ("shell_command", cmd_of(pl.get("arguments")), count_tokens(str(pl.get("arguments", ""))))
        if "apply_patch" in name:
            call_kinds[call_id] = "file_edit_out"
            return ("file_edit", "apply_patch", count_tokens(str(pl.get("input", "") or pl.get("arguments", ""))))
        call_kinds[call_id] = "other_output"
        return ("other_tool_call", name, count_tokens(str(pl.get("arguments", pl.get("input", "")))))

    if ptype2 in TOOL_OUTPUT_TYPES:
        call_id = pl.get("call_id", "")
        txt = text_of(pl)
        kind = call_kinds.get(call_id, "other_output")
        if kind == "shell_output":
            return ("shell_output", txt[:60].replace("\n", " "), count_tokens(txt))
        if kind == "file_edit_out":
            return ("file_edit", "patch result", count_tokens(txt))
        return ("other_tool_output", pl.get("name", "?"), count_tokens(txt))

    return ("", "", 0)


def percentile(values: list[int], p: float) -> float:
    """线性插值分位数。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def distribution(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "tokens": 0,
            "mean": 0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
            "outlier_threshold": 0,
            "extreme_threshold": 0,
            "outliers": 0,
            "extreme": 0,
        }
    q1 = percentile(values, 0.25)
    q3 = percentile(values, 0.75)
    iqr = q3 - q1
    outlier_threshold = q3 + 1.5 * iqr
    extreme_threshold = q3 + 3 * iqr
    return {
        "count": len(values),
        "tokens": sum(values),
        "mean": round(sum(values) / len(values), 1),
        "p50": round(percentile(values, 0.50), 1),
        "p90": round(percentile(values, 0.90), 1),
        "p95": round(percentile(values, 0.95), 1),
        "p99": round(percentile(values, 0.99), 1),
        "max": max(values),
        "outlier_threshold": round(outlier_threshold, 1),
        "extreme_threshold": round(extreme_threshold, 1),
        "outliers": sum(v > outlier_threshold for v in values),
        "extreme": sum(v > extreme_threshold for v in values),
    }


def severity(tokens: int, dist: dict) -> str:
    if tokens > dist["extreme_threshold"]:
        return "extreme"
    if tokens > dist["outlier_threshold"]:
        return "outlier"
    return ""


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def parse_since(value: str) -> datetime:
    try:
        return parse_timestamp(value)
    except (ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(
            "请输入 YYYY-MM-DD 或 YYYY-MM-DD HH:MM[:SS]，可附加时区偏移"
        ) from exc


def analyze_file(path: Path, since: datetime | None = None):
    stats = defaultdict(lambda: {"count": 0, "tokens": 0})
    truncation = {
        "tool_outputs": 0,
        "truncated_outputs": 0,
        "outputs_with_omitted_token_count": 0,
        "reported_omitted_tokens": 0,
    }
    events = []
    call_kinds: dict[str, str] = {}
    codex_usage = None  # 最后一个 token_count 事件里的官方统计
    model = None
    for line in iter_lines(path):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("type") == "turn_context" and (rec.get("payload") or {}).get("model"):
            model = rec["payload"]["model"]
        if since is not None:
            try:
                in_range = parse_timestamp(rec.get("timestamp")) >= since
            except (TypeError, ValueError, OverflowError):
                in_range = False
            if not in_range:
                # 保留工具调用类型，以便正确分类跨越起始时刻的工具输出。
                if rec.get("type") == "response_item" and (rec.get("payload") or {}).get("type") in TOOL_CALL_TYPES:
                    classify(rec, call_kinds)
                continue
        if since is None and rec.get("type") == "event_msg" and (rec.get("payload") or {}).get("type") == "token_count":
            info = (rec["payload"].get("info") or {})
            codex_usage = info.get("total_token_usage") or info.get("last_token_usage") or codex_usage
        cat, summary, toks = classify(rec, call_kinds)
        if not cat:
            continue
        if rec["type"] == "response_item" and rec["payload"].get("type") in TOOL_OUTPUT_TYPES:
            truncation["tool_outputs"] += 1
            output = text_of(rec["payload"])
            omitted_counts = OMITTED_TOKENS.findall(output)
            if omitted_counts or TRUNCATION_WARNING.search(output):
                truncation["truncated_outputs"] += 1
            if omitted_counts:
                truncation["outputs_with_omitted_token_count"] += 1
                truncation["reported_omitted_tokens"] += sum(map(int, omitted_counts))
        plain = cat.replace(" (encrypted)", "")
        stats[plain]["count"] += 1
        stats[plain]["tokens"] += toks
        events.append(
            {
                "category": plain,
                "tokens": toks,
                "summary": summary,
                "timestamp": rec.get("timestamp", ""),
            }
        )
    return {"path": str(path), "model": model, "stats": dict(stats),
            "codex_usage": codex_usage, "events": events, "truncation": truncation}


def grouped_distributions(events: list[dict]) -> dict[str, dict]:
    values = defaultdict(list)
    for event in events:
        values[event["category"]].append(event["tokens"])
    return {cat: distribution(vals) for cat, vals in values.items()}


def print_distributions(title: str, dists: dict[str, dict]):
    print(f"\n=== {title} ===")
    total = sum(d["tokens"] for d in dists.values()) or 1
    print(
        f"{'类别':<26}{'条数':>7}{'token':>12}{'占比':>8}{'均值':>10}{'p50':>10}"
        f"{'p95':>10}{'p99':>10}{'max':>10}{'离群':>8}"
    )
    for cat, d in sorted(dists.items(), key=lambda kv: -kv[1]["tokens"]):
        print(
            f"{cat:<26}{d['count']:>7}{d['tokens']:>12,}{d['tokens'] / total * 100:>7.1f}%"
            f"{d['mean']:>10,.1f}"
            f"{d['p50']:>10,.1f}{d['p95']:>10,.1f}{d['p99']:>10,.1f}"
            f"{d['max']:>10,}{d['outliers']:>8}"
        )


def print_truncation(stats: dict[str, int]):
    total = stats["tool_outputs"]
    truncated = stats["truncated_outputs"]
    counted = stats["outputs_with_omitted_token_count"]
    rate = truncated / total * 100 if total else 0
    print(
        f"  工具输出截断: {truncated:,}/{total:,} ({rate:.1f}%)，"
        f"{counted:,} 条输出共报告省略 {stats['reported_omitted_tokens']:,} token，"
        f"{truncated - counted:,} 条未报告省略量"
    )


def print_events(title: str, events: list[dict], dists: dict[str, dict], top: int):
    if not top:
        return
    print(f"\n=== {title} (IQR 离群阈值) ===")
    for event in sorted(events, key=lambda e: e["tokens"], reverse=True)[:top]:
        dist = dists[event["category"]]
        level = severity(event["tokens"], dist) or "-"
        preview = event["summary"].replace("\n", " ")[:90]
        print(
            f"{event['tokens']:>9,} tok  {level:<7} {event['category']:<24} "
            f"{event['timestamp'][:19]}  {event['source']}"
        )
        print(f"  {preview}")


def main():
    ap = argparse.ArgumentParser(description="按内容类型统计 Codex 会话日志的 token 分布")
    ap.add_argument("paths", nargs="*", default=None)
    ap.add_argument("--top", type=int, default=10, help="列出全局最大的 N 条内容; 0 表示不列")
    ap.add_argument("--summary-only", action="store_true", help="只输出全局汇总, 不逐文件打印")
    ap.add_argument("--json", metavar="OUT", help="同时写出 JSON 结果")
    ap.add_argument("--since", type=parse_since, metavar="DATE[ TIME]",
                    help="从指定时刻开始统计（含该时刻）。只填日期时从当天 00:00 开始，默认使用本地时区")
    args = ap.parse_args()

    roots = [Path(p).expanduser() for p in (args.paths or ["~/.codex/sessions"])]
    files = []
    for r in roots:
        if r.is_dir():
            files += sorted(r.rglob("*.jsonl")) + sorted(r.rglob("*.jsonl.zst"))
        elif r.exists():
            files.append(r)
    if not files:
        sys.exit("未找到会话文件")

    results = []
    all_events = []
    truncation_totals = defaultdict(int)
    for f in files:
        try:
            r = analyze_file(f, args.since)
        except Exception as e:
            print(f"[跳过] {f}: {e}", file=sys.stderr)
            continue
        if args.since is not None and not r["events"]:
            continue
        results.append(r)
        for field, value in r["truncation"].items():
            truncation_totals[field] += value
        for event in r["events"]:
            event["source"] = f.name
            all_events.append(event)

        if not args.summary_only:
            file_dists = grouped_distributions(r["events"])
            print_distributions(f"{f.name} (model: {r['model'] or '?'})", file_dists)
            print_truncation(r["truncation"])
            if r["codex_usage"]:
                print(f"  Codex 官方 total_token_usage: {json.dumps(r['codex_usage'], ensure_ascii=False)}")

    grand_dists = grouped_distributions(all_events)
    print_distributions("汇总", grand_dists)
    print_truncation(truncation_totals)
    print_events("全局最大内容", all_events, grand_dists, args.top)
    user_dist = grand_dists.get("user_input")
    user_outliers = (
        [
            event for event in all_events
            if event["category"] == "user_input"
            and severity(event["tokens"], user_dist)
        ]
        if user_dist
        else []
    )
    if user_outliers:
        print_events("真实 user_input 离群项", user_outliers, grand_dists, min(args.top, 10))
    else:
        print("\n=== 真实 user_input 离群项 ===\n未发现 IQR 离群项")

    if args.json:
        for result in results:
            result["distribution"] = grouped_distributions(result.pop("events"))
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\nJSON 已写入 {args.json}")
    if _ENC is None:
        print("\n提示: 未安装 tiktoken, token 数为 chars/4 估算; `pip install tiktoken` 可精确计数")


if __name__ == "__main__":
    main()
