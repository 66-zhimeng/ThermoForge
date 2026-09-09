import json
from pathlib import Path
import pandas as pd
import pyarrow as pa
from thermoforge_research.boundary_retest import load_retests
from thermoforge_v2.evidence_projection import safe_feedback
from thermoforge_webui.screens.research_evidence import issue_table_rows
from thermoforge_v2.admission import guard_observed_development_dates, assess_physical_admission
from datetime import datetime, timezone
from types import SimpleNamespace
import pytest


def test_real_replay_identities_and_arrow_table(tmp_path):
    records = [json.loads(p.read_text(encoding='utf-8')) for p in
               (Path(__file__).parents[1]/'docs/evidence/fan-retests').glob('*-candidate-*.json')]
    assert {r['track_id'] for r in records} == {'candidate-1', 'candidate-2'}
    for record in records:
        target = tmp_path/'boundary_retests'/'EXP-0002'
        target.mkdir(parents=True, exist_ok=True)
        (target/(record['id']+'.json')).write_text(json.dumps(record), encoding='utf-8')
    selected = load_retests(tmp_path, records[0]['run_id'], 'candidate-1', 'EXP-0002')
    assert selected and all(r['track_id'] == 'candidate-1' for r in selected)
    assert not load_retests(tmp_path, 'another-run', 'candidate-1')
    diag = selected[0]['result']['diagnostics']['train']
    assert diag['boundary_summary']['failed_rules'] == ['B07', 'B16', 'B20']
    assert pa.Table.from_pandas(pd.DataFrame(issue_table_rows(diag['boundary_summary']['issues']))).num_rows == 8
    assert len(diag['boundary_probe']['rules']['B07']['cases'][0]['actual']) == 17
    assert 'A' not in selected[0]['result']['diagnostics']


def test_thermal_projection_keeps_ports_but_not_untrusted_nested_data():
    from test_chiller_component import component
    from thermoforge_research.chiller_boundary import run_chiller_boundaries
    probe = run_chiller_boundaries(component())
    probe['rules']['B09']['cases'][0]['actual']['A'] = {'secret':999}
    result = safe_feedback({'diagnostics':{'train':{'boundary_probe':probe}, 'A':{'secret':999}}})
    case = result['diagnostics']['train']['boundary_probe']['rules']['B09']['cases'][0]
    assert case['inputs']['m_chw'] == 10
    assert case['actual']['outputs']['q_actual_kw'] == 100
    assert 'secret' not in str(result)


def test_observed_days_cannot_become_holdout():
    times = [datetime(2025,6,15,17,tzinfo=timezone.utc), datetime(2025,7,1,tzinfo=timezone.utc)]
    with pytest.raises(ValueError, match='开发'):
        guard_observed_development_dates({'goal_id':'RG-0033'}, times, [0])
    with pytest.raises(ValueError):
        guard_observed_development_dates({'goal_id':'RG-0033'}, times, [1], ['ch_01'])
    guard_observed_development_dates({'goal_id':'RG-0033'}, times, [1])
    with pytest.raises(ValueError, match='开发'):
        guard_observed_development_dates({'goal_id':'RG-0034'}, times, [0])


def test_exploration_does_not_require_setpoint_but_still_checks_sources(tmp_path):
    goal = {'object_model':'chiller.v2', 'purpose':'exploratory_chiller_research'}
    view = {'dataset':'D@rev_0001','objects':['ch_01'],'features':['inlet_t'],'target':'power'}
    port = {'direction':'inlet','quantity':'temperature','unit':'degC','medium':'water'}
    point = dict(port='in', kind='measured', quantity='temperature', unit='degC', medium='water', revision='r1',
                 source_evidence='synthetic', quality='verified', alignment='verified', uncertainty=.1)
    catalog = dict(dataset_ref=view['dataset'],revision='r1',ports={'in':port},points={'ch_01.inlet_t':point},
                   objects={'ch_01':{'mode':'normal','roles':{'inlet_t':'in'}}},
                   labels={'ch_01.power':{'evidence':'synthetic','role':'training_label','verified':True}})
    variables = [{'variable_id':'ch_01.inlet_t','unit':'degC'}]
    result=assess_physical_admission(SimpleNamespace(research_root=tmp_path),goal,view,variables,catalog_override=catalog)
    assert result['status']=='ready' and 'unknown' in result['control_identifiability']
    catalog['points']={}
    assert assess_physical_admission(SimpleNamespace(research_root=tmp_path),goal,view,variables,catalog_override=catalog)['status']=='blocked'
