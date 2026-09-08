import json
import sqlite3
from thermoforge_webui.services.overview import merge_goals, v2_snapshot


def test_overview_reads_v2_without_creating_database(tmp_path):
    assert v2_snapshot(tmp_path) == {'runs': [], 'jobs': [], 'error': None}
    assert not (tmp_path / 'v2').exists()
    root = tmp_path / 'v2'
    root.mkdir()
    with sqlite3.connect(root / 'state.sqlite3') as db:
        db.execute('CREATE TABLE runs (data TEXT)')
        db.execute('CREATE TABLE records (kind TEXT, data TEXT)')
        for run in [{'run_id': 'old', 'created_at': 1}, {'run_id': 'new', 'created_at': 2}]:
            db.execute('INSERT INTO runs VALUES (?)', (json.dumps(run),))
        db.execute('INSERT INTO records VALUES (?, ?)', ('jobs', json.dumps({'id': 'j', 'created_at': 3})))
    result = v2_snapshot(tmp_path)
    assert [r['run_id'] for r in result['runs']] == ['new', 'old']
    assert result['jobs'][0]['id'] == 'j'


def test_overview_merges_recent_goal_and_scoped_jobs_without_mutating_legacy():
    status = {'goals': [{'goal_id': 'RG-0001', 'experiments': {'total': 2}, 'last_activity': '2020-01-01'}]}
    run = {'run_id': 'r', 'config': {'goal_id': 'RG-0030'}, 'created_at': 1700000000,
           'protocol': {'goal_definition': {'name': 'New goal'}}}
    snapshot = {'runs': [run], 'jobs': [{'run_id': 'r', 'id': 'j'}, {'run_id': 'unknown'}]}
    result = merge_goals(status, snapshot)
    assert result['goals'][0]['goal_id'] == 'RG-0030'
    assert result['goals'][0]['experiments']['total'] == 1
    assert result['goals'][1]['experiments']['total'] == 2
    assert len(status['goals']) == 1
