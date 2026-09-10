import numpy as np
from thermoforge_data.chiller_inputs import mix_temperature, allocate_flow


def test_parallel_mix_missing_zero_negative():
    out = mix_temperature([[1,0,0,-1,1],[3,2,0,2,2]], [[10,np.nan,10,10,np.nan],[20,20,20,20,20]])
    np.testing.assert_allclose(out[:2], [17.5,20])
    assert np.isnan(out[2:]).all()


def test_flow_conservation_and_no_fallback():
    out = allocate_flow([[10,10,0,10,10],[20,20,0,20,20]],
                        [[30,0,0,30,np.nan],[60,0,0,60,60]],
                        [[1,0,0,0,1],[1,0,0,1,1]])
    np.testing.assert_allclose(out[:,0], [10,20])
    assert np.isnan(out[:,1]).all()
    assert (out[:,2] == 0).all()
    assert np.isnan(out[:,3:]).all()


def test_heat_estimate_has_no_negative_clipping():
    tin = mix_temperature([[1],[1]], [[10],[10]])
    tout = mix_temperature([[1],[1]], [[12],[12]])
    assert float((1.163*100*(tin-tout))[0]) < 0


def test_design_import_missing_fields_pending_and_idempotent(tmp_path):
    from thermoforge_v2.device_profiles import ProfileStore
    from thermoforge_v2.design_catalog import import_chillers
    store = ProfileStore(tmp_path)
    response = {'url':'http://example.test/catalog','queried_at':'2026-09-09', 'response':{'data':{'devices':[
        {'device_id':'ch_01','device_type':'refrigeration_cycle','current_design_params':{'P_des':1166},
         'field_metadata':[{'key':'P_des','unit':'kW','value':1166}]}]}}}
    result = import_chillers(store,response,'DATA')
    d=store.get(result[0]['id'])
    assert set(d['parameters']) == {'rated_power_kw'}
    assert d['parameters']['rated_power_kw']['confirmation']=='pending'
    assert import_chillers(store,response,'DATA')[0]['status']=='existing_not_overwritten'
    assert len(store.history(d['id']))==1


def test_scalar_chiller_executes_invalid_input_and_batch_probes():
    import pandas as pd
    from thermoforge_research.diagnostics import run_device_boundaries, boundary_issue_summary
    class Bad:
        def predict(self, frame):
            return np.full(len(frame), -3.)
    frame=pd.DataFrame({'evaporator_return_t':[15.,20.],'condenser_return_t':[25.,30.],
                        'evaporator_f':[100.,200.],'condenser_f':[200.,300.]})
    result=run_device_boundaries(Bad(),frame,list(frame),'power',component_type='chiller_api')
    assert result['hard_gate']['status']=='fail'
    assert result['rules']['B16']['status']=='fail'
    assert not result['certified']
    assert boundary_issue_summary(result)['failed_case_count'] > 0
    import json
    json.dumps(result, allow_nan=False)


def test_exploratory_admission_does_not_allow_output_dependency(tmp_path):
    import json
    from types import SimpleNamespace
    from thermoforge_v2.admission import assess_physical_admission
    source={'variable_id':'ch_01.power','source_kind':'measured','unit':'kW'}
    parents=[source]+[{'variable_id':f'h.{p}','unit':'Cel' if p.startswith('t_') else 'm3/h'} for p in ['f','t_return','t_supply']]
    contract={'version':1,'source_ref':'RAW@rev_0001','scope':'exploratory_estimates_only',
              'topology':{'source':'user','header_arrangement':'parallel','chilled_headers':['h'],
                          'pump_chiller_mapping':{'ch_01':{'cooling_pump':'p'}}},
              'variables':{'ch_01.evaporator_return_t':{'role':'inlet','method':'parallel_flow_weighted_return',
                  'unit':'Cel','dependencies':['h.f','h.t_return']}}}
    def write():
        (tmp_path/'lineage.json').write_text(json.dumps({'derived_from':'RAW@rev_0001','chiller_inlet_contract':contract}))
    write()
    vault=SimpleNamespace(resolve=lambda ref:SimpleNamespace(path=tmp_path),load_variables=lambda ref:parents)
    ctx=SimpleNamespace(vault=vault,research_root=tmp_path)
    goal={'goal_id':'RG-0033','object_model':'chiller_api.v1','purpose':'exploratory_chiller_research'}
    view={'dataset':'D@rev_0001','objects':['ch_01'],'features':['evaporator_return_t'],'target':'power'}
    variables=parents+[{'variable_id':'ch_01.evaporator_return_t','source_kind':'estimated','unit':'Cel'}]
    assert assess_physical_admission(ctx,goal,view,variables)['status']=='ready'
    contract['variables']['ch_01.evaporator_return_t']['dependencies']=['h.f','h.t_supply'];write()
    assert assess_physical_admission(ctx,goal,view,variables)['status']=='blocked'
    goal['purpose']='simulation_component_research'
    assert assess_physical_admission(ctx,goal,view,variables)['status']=='blocked'
