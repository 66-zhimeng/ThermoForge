"""Internal experiment feedback must survive the public 32 KB response limit."""
import copy

from test_v2_research_tools import setup, idea, experiment
from thermoforge_research.envelope import finalize_envelope, make_envelope
from thermoforge_research.tools import _metrics_summary


def large_report():
    cases = [{'name': f'probe_{i}', 'status': 'fail', 'inputs': {'flow': i},
              'actual': -i, 'expected': 'nonnegative ' + 'detail '*150} for i in range(80)]
    surface = {'metrics': {'RMSE': 96.5, 'CVRMSE': .4}, 'n_samples': 1821,
               'boundary_probe': {'rules': {'B16': {'status': 'fail', 'cases': cases}}}}
    return {'status': 'completed', 'metrics': {'surfaces': {
        'train': copy.deepcopy(surface), 'validate': surface,
        'A': {'metrics': {'RMSE': 987654321}, 'n_samples': 99}}}}


def test_large_report_settles_successfully_without_losing_boundary_cases(setup, monkeypatch, tmp_path):
    import thermoforge_research.tools as kernel
    _, store, run_id, tools = setup
    report = large_report()
    public = finalize_envelope(make_envelope('test', summary=_metrics_summary(copy.deepcopy(report))), tmp_path)
    assert public['truncated']  # Reproduce the triggering response size.
    calls = []
    def completed_report(*args, **kwargs):
        calls.append(1)
        return copy.deepcopy(report)
    monkeypatch.setattr(kernel, 'run_experiment', completed_report)
    result = experiment(tools, idea(tools), key='large-feedback')
    assert result['ok'], result
    jobs = store.snapshot(run_id)['jobs']
    job = jobs[0]
    assert job['status'] == 'completed'
    feedback = job['result']
    assert feedback['metrics']['RMSE'] == 96.5
    assert feedback['diagnostics']['validate']['boundary_summary']['failed_case_count'] == 80
    assert '987654321' not in str(feedback)
    assert len(calls) == 1
