"""Read-only overview projection of the V2 control plane."""
from __future__ import annotations

import copy
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def activity_time(value):
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc).isoformat()
    return str(value or '')


def v2_snapshot(research_root: Path) -> dict:
    path = research_root / 'v2' / 'state.sqlite3'
    if not path.exists():
        return {'runs': [], 'jobs': [], 'error': None}
    try:
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            db.execute('BEGIN')
            runs = [json.loads(r[0]) for r in db.execute('SELECT data FROM runs')]
            tracks = [json.loads(r[0]) for r in db.execute('SELECT data FROM tracks')]
            jobs = [json.loads(r[0]) for r in db.execute("SELECT data FROM records WHERE kind='jobs'")]
        runs.sort(key=lambda r: r.get('updated_at') or r.get('created_at') or 0, reverse=True)
        jobs.sort(key=lambda r: r.get('created_at') or 0, reverse=True)
        return {'runs': runs, 'jobs': jobs, 'tracks': tracks, 'error': None}
    except (sqlite3.Error, OSError, ValueError) as exc:
        return {'runs': [], 'jobs': [], 'error': f'V2 研发记录暂时无法读取：{exc}'}


def merge_goals(status: dict, snapshot: dict) -> dict:
    result = copy.deepcopy(status)
    goals = {g['goal_id']: g for g in result.get('goals', [])}
    runs = {r['run_id']: r for r in snapshot['runs']}
    for run in snapshot['runs']:
        goal_id = run['config']['goal_id']
        definition = run.get('protocol', {}).get('goal_definition', {})
        goal = goals.setdefault(goal_id, {'goal_id': goal_id, 'name': definition.get('name', goal_id),
                                         'status': 'active', 'experiments': {'total': 0}})
        goal['last_activity'] = max(activity_time(goal.get('last_activity')),
                                    activity_time(run.get('updated_at') or run.get('created_at')))
        goal.setdefault('v2_runs', []).append(run)
    for job in snapshot['jobs']:
        run = runs.get(job['run_id'])
        if run:
            goal = goals[run['config']['goal_id']]
            goal['experiments']['total'] = goal['experiments'].get('total', 0) + 1
    result['goals'] = sorted(goals.values(), key=lambda g: activity_time(g.get('last_activity')), reverse=True)
    return result
