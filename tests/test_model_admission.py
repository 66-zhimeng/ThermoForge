import copy

import pytest

from thermoforge_v2.model_admission import ROLES, resolve_model, model_options
from thermoforge_v2.device_profiles import digest
from thermoforge_research.error_feedback import explain_error
from test_v2_research_tools import setup, idea, experiment
from phase2_helpers import PHYSICS_INPUTS


def protocol():
    snapshot = {'devices': [{'effective_parameters': {
        'rated_cooling_kw': {'value': 9672, 'unit': 'kW'},
        'rated_power_kw': {'value': 1166, 'unit': 'kW'},
    }}]}
    snapshot['sha256'] = digest(snapshot)
    return {'goal_definition': {'object_model': 'chiller.v1', 'target': 'input_power'},
            'view_definition': {'features': list(ROLES['cooling_balance_v2'])},
            'device_snapshot': snapshot}


def model(**hp):
    return {'category': 'physics', 'physics': 'cooling_balance_v2', 'hyperparameters': hp}


def test_frozen_parameters_are_resolved_without_mutating_request():
    p, m = protocol(), model()
    resolved = resolve_model(m, p)
    assert resolved['hyperparameters']['rated_power_kw'] == 1166
    assert resolved['hyperparameters']['rated_capacity_kw'] == 9672
    assert not m['hyperparameters']
    assert resolve_model(resolved, p) == resolved
    with pytest.raises(ValueError, match='冲突'):
        resolve_model(model(rated_power_kw=1), p)


@pytest.mark.parametrize('fault', ['missing', 'unit', 'hash', 'heterogeneous'])
def test_invalid_design_parameters_fail_closed(fault):
    p = protocol()
    snap = p['device_snapshot']
    if fault == 'missing':
        snap['devices'][0]['effective_parameters'].pop('rated_power_kw')
    elif fault == 'unit':
        snap['devices'][0]['effective_parameters']['rated_power_kw']['unit'] = 'W'
    elif fault == 'heterogeneous':
        snap['devices'].append(copy.deepcopy(snap['devices'][0]))
        snap['devices'][1]['effective_parameters']['rated_power_kw']['value'] = 2000
    if fault != 'hash':
        snap['sha256'] = digest({k:v for k,v in snap.items() if k != 'sha256'})
    else:
        snap['sha256'] = 'bad'
    with pytest.raises(ValueError, match='MODEL_PARAMETERS'):
        resolve_model(model(), p)


@pytest.mark.parametrize('family,target', [('gordon_ng','power'), ('cooling_balance_v2','power'),
                                         ('cooling_balance_v2','heat_estimate')])
def test_observed_failed_families_are_rejected_for_inlet_only_chiller(family, target):
    p = protocol()
    p['goal_definition'].update(object_model='chiller_api.v1', target=target)
    with pytest.raises(ValueError, match='MODEL_COMPATIBILITY'):
        resolve_model(dict(model(), physics=family), p)
    available, rejected = model_options(p, list(ROLES))
    assert not available and len(rejected) == 4


def test_error_feedback_retains_exception_when_traceback_is_long():
    error = 'Traceback (most recent call last):\n' + '  deep stack\n'*150 + 'ValueError: v2 模型必须提供 rated_power_kw'
    feedback = explain_error(error)
    assert feedback.startswith('ValueError: v2 模型必须提供 rated_power_kw')
    assert len(feedback) <= 1800


def test_invalid_roles_reserve_no_experiment_and_valid_data_still_trains(setup):
    _, store, run_id, tools = setup
    before = store.get_run(run_id)
    bad = tools.call('research_experiment_run', {
        'idea_id': idea(tools), 'idempotency_key': 'bad-role',
        'model': {'category': 'physics', 'physics': 'gordon_ng',
                  'hyperparameters': {'inputs': 'evaporator_return_t=f1'}}})
    assert not bad['ok'] and 'MODEL_COMPATIBILITY' in str(bad)
    assert store.get_run(run_id) == before
    good = experiment(tools, idea(tools), key='valid-after-rejection')
    assert good['ok'], good


def test_resolved_parameters_build_and_fit_real_physics_model():
    from thermoforge_research._child import _build_physics
    from phase2_helpers import _series
    import pandas as pd
    p = protocol()
    p['view_definition']['features'] = ['evap_chw_flow', 'evap_chw_supply_temp', 'evap_chw_return_temp', 'cw_supply_temp']
    resolved = resolve_model(model(inputs=PHYSICS_INPUTS), p)
    estimator = _build_physics(resolved['hyperparameters'], resolved['physics'])
    frame = pd.DataFrame(_series(192, 0))
    estimator.fit(frame, frame['input_power'])
    prediction = estimator.predict(frame)
    assert len(prediction) == len(frame)
    import numpy as np
    assert np.isfinite(prediction).all()
