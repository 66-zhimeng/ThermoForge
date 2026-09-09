import json
import pytest
from thermoforge_models.chiller_component import ChillerComponent
from thermoforge_research.diagnostics import run_device_boundaries


def component():
    return ChillerComponent(100, 5, 20, 2, 1, .9, 4, (0, 40), (1, 10),
                            'synthetic test parameters', 'synthetic rectangular domain', 'test-v1')


def inputs():
    return dict(t_chw_in=12, t_chw_set=7, t_cw_in=25, m_chw=10, m_cw=5, enabled=True)


def test_capacity_and_energy():
    result = component().evaluate(inputs())
    assert result['status'] == 'capacity_limited'
    out = result['outputs']
    assert out['q_actual_kw'] == 100
    assert out['t_chw_out'] == 9.5
    assert out['unmet_load_kw'] == 100
    assert out['q_reject_kw'] == 118
    assert out['t_cw_out'] == 30.9


@pytest.mark.parametrize('changes,status', [({'enabled':False}, 'off'),
    ({'t_chw_set':12}, 'standby'), ({'t_chw_set':11.9}, 'rejected'),
    ({'m_chw':0}, 'rejected'), ({'m_cw':-1}, 'rejected'),
    ({'t_cw_in':333}, 'rejected'), ({'t_cw_in':None}, 'rejected'),
    ({'t_cw_in':float('inf')}, 'rejected'), ({'enabled':1}, 'rejected')])
def test_branches(changes, status):
    assert component().evaluate({**inputs(), **changes})['status'] == status


def test_no_flow_off_is_undefined():
    out = component().evaluate({**inputs(), 'enabled':False, 'm_chw':0})['outputs']
    assert out['t_chw_out'] is None and out['cop'] is None


def test_suite_executes_and_cannot_certify():
    report = run_device_boundaries(component(), None, [], None, component_type='chiller')
    assert not report['hard_gate']['failed_rules']
    assert len(report['rules']) == 21 and not report['certified']
    assert sum(len(r['cases']) for r in report['rules'].values()) > 40
    json.dumps(report, allow_nan=False)


def test_zero_fake_fails_coverage():
    class Fake(ChillerComponent):
        def evaluate(self, data):
            return super().evaluate({**data, 'enabled':False})
    report = run_device_boundaries(Fake(**component().manifest()), None, [], None, component_type='chiller')
    assert report['hard_gate']['failed_rules']


def test_underflow_cannot_divide_by_zero():
    from dataclasses import replace
    tiny = replace(component(), cp=5e-324, flow_domain=(5e-324, 10))
    assert tiny.evaluate({**inputs(), 'm_chw':5e-324})['reason'] == 'invalid_heat_capacity_rate'
