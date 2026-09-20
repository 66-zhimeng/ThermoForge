"""Per-track accounting and measured report reserve, independent of global budget."""

from .usage import track_tokens

def track_limit(run, track):
    config = run['config']
    if config.get('token_budget_unlimited'): return None
    if track.get('track_id') == 'main' and config.get('token_budget_main') is not None:
        return config['token_budget_main']
    return config.get('token_budget_per_track')


def track_budget(run, track):
    usage = track.get("usage") or {}
    def tokens(part):
        return max(int(part.get("totalTokens") or 0),
                   int(part.get("inputTokens") or 0) + int(part.get("outputTokens") or 0))
    used = track_tokens(track, run["config"].get("token_budget_excludes_cached", True))
    limit = track_limit(run, track)
    remaining = max(0, limit - used) if limit is not None else None
    reserve = max((limit + 3) // 4, (tokens(usage.get("last") or {}) * 24 + 4) // 5) if limit else 0
    return {"track_tokens_used": used, "track_tokens_remaining": remaining,
            "track_report_reserve": reserve,
            "track_closing_for_tokens": remaining is not None and remaining <= reserve}
