"""Persisted research evidence for operators; no model reasoning or report evaluation."""
import json
import math
import re
from collections import Counter
from urllib.parse import urlsplit, urlunsplit
from thermoforge_v2.evidence_projection import project_record


def _safe(value):
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items()
                if not re.search(r"secret|password|api.?key|authorization|credential", k, re.I)}
    if isinstance(value, list):
        return [_safe(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)
        value = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._-]+", r"\1[REDACTED]", value)
        value = re.sub(r"(?i)((?:api[_-]?key|password|secret|access_token|token)\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", value)
        def clean_url(match):
            u = urlsplit(match.group())
            return urlunsplit((u.scheme, u.netloc.split('@')[-1], u.path, '', ''))
        return re.sub(r"https?://[^\s\"<>]+", clean_url, value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def load_events(client, run_id, max_pages=20):
    events, cursor = [], 0
    for _ in range(max_pages):
        page = client.events(run_id, after=cursor, limit=1000)
        batch = page.get("events") or []
        events.extend(batch)
        next_cursor = page.get("cursor", cursor)
        if not batch or next_cursor <= cursor or len(batch) < 1000:
            return events, True
        cursor = next_cursor
    return events, False


def build_trace(snapshot, events=None, events_complete=False):
    run = snapshot.get("run") or {}
    config = run.get("config") or {}
    tracks = []
    for track in snapshot.get("tracks") or []:
        usage = (track.get("usage") or {}).get("total") or {}
        tracks.append({"track_id": track.get("track_id"), "status": track.get("status"),
                       "budget": config.get("token_budget_per_track"),
                       **{k: usage.get(k) for k in ("inputTokens", "cachedInputTokens", "outputTokens", "totalTokens")}})
    tools = Counter()
    failures = Counter()
    calls = []
    for event in events if events is not None else snapshot.get("events") or []:
        if event.get("kind") != "tool.completed":
            continue
        p = event.get("payload") or {}
        name = p.get("name", "unknown")
        tools[name] += 1
        if p.get("ok") is False:
            failures[name] += 1
        calls.append({"seq": event.get("seq"), "at": event.get("at"), "track_id": event.get("track_id"),
                      **{k: p.get(k) for k in ("name", "ok", "duration_ms", "error_code", "response_bytes")}})
    records = {kind: [project_record(kind, r) for r in snapshot.get(kind) or []]
               for kind in ("sources", "ideas", "proposals", "findings", "decisions", "stops")}
    closure = run.get("research_closure") or {}
    trace = {"run_id": run.get("run_id"), "status": run.get("status"),
             "token_budget_unlimited": config.get("token_budget_unlimited",False), "token_budget": None if config.get("token_budget_unlimited") else config.get("token_budget"), "tokens_used": run.get("tokens_used"),
             "tracks": tracks, "budget_closure": {k: closure.get(k) for k in (
                 "reason", "triggered_at", "tokens_used", "tokens_remaining", "reserve_tokens", "estimation_method")},
             "events_complete": events_complete,
             "tools": [{"tool": name, "calls": count, "failures": failures[name]} for name, count in tools.items()],
             "tool_calls": calls, **records,
             "scope": "Persisted operator-facing evidence, not private reasoning; no final holdout evaluation."}
    return _safe(trace)


def export_trace(trace):
    document = json.dumps(trace, ensure_ascii=False, indent=2, allow_nan=False)
    markdown = "# 研发过程证据\n\n仅包含已保存的工具调用与来源、方案和决策摘要，不是内部思维链。\n\n```json\n" + document + "\n```\n"
    return document, markdown
