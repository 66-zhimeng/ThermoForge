import json
import numpy as np
import pandas as pd
from thermoforge_models.baseline import LinearBaseline
from thermoforge_models.thermal_component import PlateExchanger
from thermoforge_research.diagnostics import run_device_boundaries


def frame():
    return pd.DataFrame({'status_frequency': np.linspace(1., 50., 50)})


def test_actual_fitted_ridge_artifact_is_executed_and_not_certified(tmp_path):
    x = frame()
    trained = LinearBaseline(method='ridge').fit(x, 2*x.status_frequency, feature_order=list(x))
    trained.save(tmp_path)
    artifact = LinearBaseline.load(tmp_path)
    before = artifact.predict(x)
    result = run_device_boundaries(artifact, x, list(x), 'power', component_type='cooling_tower_fan')
    assert result['sampled_rows'] == 32
    assert result['rules']['B20']['cases'][0]['status'] == 'pass'
    assert result['rules']['B07']['status'] == 'fail'  # unrestricted negative frequency
    assert result['hard_gate']['status'] == 'fail'
    assert not result['certified']
    np.testing.assert_array_equal(before, artifact.predict(x))
    json.dumps(result, allow_nan=False)


def test_all_rejection_and_zero_cheats_fail_coverage():
    class Reject:
        def predict(self, x): raise ValueError('no')
    class Zero:
        def predict(self, x): return np.zeros(len(x))
    for model in (Reject(), Zero()):
        result = run_device_boundaries(model, frame(), ['status_frequency'], 'power', component_type='fan')
        assert result['rules']['B20']['status'] == 'fail'
        assert not result['certified']


def test_batch_history_dependence_is_detected():
    class BatchDependent:
        def predict(self, x): return x.status_frequency.to_numpy() + len(x)
    result = run_device_boundaries(BatchDependent(), frame(), ['status_frequency'], 'power', component_type='fan')
    assert result['rules']['B15']['status'] == 'fail'


def test_undeclared_target_dependency_is_detected():
    class Leaks:
        def predict(self, x): return x.status_frequency.to_numpy() + x.get('power', 0)
    result = run_device_boundaries(Leaks(), frame(), ['status_frequency'], 'power', component_type='fan')
    assert result['rules']['B01']['status'] == 'fail'


def test_reference_plate_keeps_unknown_and_no_site_fit_claim():
    model = PlateExchanger(10, 4.18, (1, 90), (.1, 20), 'synthetic', 'synthetic', 'v1')
    result = run_device_boundaries(model, None, [], None, component_type='hx')
    assert result['rules']['B09']['status'] == 'pass'
    assert result['hard_gate']['status'] == 'unknown'
    assert not result['site_fit_verified']
    assert not result['certified']


def test_scalar_chiller_cannot_claim_complete_device_boundaries():
    result = run_device_boundaries(object(), None, [], None, component_type='chiller')
    assert result['status'] == 'unsupported'
    assert len(result['hard_gate']['unknown_rules']) == 21


def test_no_samples_cannot_pass():
    result = run_device_boundaries(object(), frame().iloc[:0], ['status_frequency'], 'power', component_type='fan')
    assert result['hard_gate']['status'] == 'unknown'
    assert not result['certified']
