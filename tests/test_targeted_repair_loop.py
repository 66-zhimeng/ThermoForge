import copy
import numpy as np
import pandas as pd
import pytest
from thermoforge_research.diagnostics import residual_diagnostics, input_ambiguity
from thermoforge_v2.evidence_projection import safe_feedback
from thermoforge_v2.feedback import repair_comparison
from thermoforge_v2.repair_budget import qualifies_for_repair
from test_v2_autonomous_tools import autonomy, ready, new_idea, proposal, run_proposal, finding


def test_same_input_conflicting_targets_and_failure_examples_survive_projection():
    frame = pd.DataFrame({'flow':[1.,1.,3.,3.], 'temp':[10.,10.,20.,20.], 'object_id':['a']*4})
    diagnostics = residual_diagnostics(frame, np.array([0.,100.,2.,2.]), np.array([-5.,90.,2.,2.]), ['flow','temp'])
    assert diagnostics['input_ambiguity']['examples'][0]['target_gap'] == 100
    assert diagnostics['negative_examples'][0]['inputs'] == {'flow':1.,'temp':10.}
    feedback = safe_feedback({'feedback_surface':'validate','diagnostics':{'validate':{'diagnostics':diagnostics}}})
    assert feedback['diagnostics']['validate']['diagnostics']['input_ambiguity']['examples'][0]['target_gap'] == 100
    frame['object_id'] = ['a','b','c','d']
    assert input_ambiguity(frame, np.array([0.,100.,2.,2.]), ['flow','temp'])['near_pair_count'] == 0


def test_ambiguity_is_bounded_and_does_not_impute_missing_inputs():
    frame = pd.DataFrame({'x': [np.nan]+[1.]*1000})
    audit = input_ambiguity(frame, np.arange(1001.), ['x'])
    assert audit['sampled_rows'] == 512 and audit['excluded_nonfinite_rows'] == 1
    assert len(audit['examples']) <= 8


def test_repair_comparison_requires_identical_inputs_and_known_pass():
    def feedback(status, x=1):
        return {'diagnostics':{'train':{'boundary_probe':{'rules':{'B07':{'cases':[
            {'name':'negative','inputs':{'x':x},'expected':'nonnegative','status':status}]}}}}}}
    parent = {'id':'job', 'result':feedback('fail')}
    assert repair_comparison(parent, feedback('pass'))['resolved_cases'] == 1
    assert repair_comparison(parent, feedback('unknown'))['unverified_cases'] == 1
    assert repair_comparison(parent, feedback('pass', 2))['retested_failed_cases'] == 0


def test_extra_slot_requires_evidence_changed_model_and_global_capacity():
    run = {'config':{'max_experiments_per_track':1,'max_experiments':3,'repair_experiments_per_track':1},'experiments_reserved':1}
    job = {'id':'job','status':'completed','experiment_fingerprint':'old','result':{'diagnostics':{'train':{'boundary_summary':{'failed_case_count':1}}}}}
    p = {'purpose':'refine','finding_ids':['f'],'parent_job_ids':['job'],'experiment_fingerprint':'new'}
    assert qualifies_for_repair(run,[job],p)
    for key,value in [('purpose','explore'),('finding_ids',[]),('parent_job_ids',[]),('experiment_fingerprint','old')]:
        assert not qualifies_for_repair(run,[job],dict(p,**{key:value}))
    assert not qualifies_for_repair(run,[job,job],p)
    run['experiments_reserved']=3
    assert not qualifies_for_repair(run,[job],p)


def test_real_proposal_and_reservation_use_repair_slot(autonomy, monkeypatch):
    import thermoforge_research.tools as kernel
    store,rid,tracks,frozen=ready(autonomy)
    store.control(rid,'update',changes={'max_experiments_per_track':1})
    report = {'status':'completed','metrics':{'surfaces':{'validate':{'metrics':{'RMSE':1},
        'diagnostics':{'all':{'negative_prediction_count':1}}}}}}
    monkeypatch.setattr(kernel,'run_experiment',lambda *a,**k:copy.deepcopy(report))
    first=run_proposal(tracks[0],frozen[0]); assert first['ok'],first
    jid=first['id']; iid=frozen[0]['summary']['idea_id']
    finding(tracks[0],jid,iid)
    revised={'category':'data','estimator':'ridge','hyperparameters':{'alpha':2}}
    idea_id=new_idea(tracks[0],parent_job_ids=[jid])
    p=proposal(tracks[0],idea_id,revised,key='repair',purpose='refine'); assert p['ok'],p
    result=run_proposal(tracks[0],p,key='repair',model=revised); assert result['ok'],result
    jobs=store.snapshot(rid)['jobs']
    assert jobs[-1]['repair_slot'] is True
    assert store.get_run(rid)['experiments_reserved']==2
