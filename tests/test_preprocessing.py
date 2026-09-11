import json
import numpy as np
import pandas as pd
import pytest
from thermoforge_research.preprocessing import process_training, parse_spec


def data():
    return pd.DataFrame({'object_id':['a']*8,'timestamp':pd.date_range('2025-01-01',periods=8,freq='15min',tz='UTC'),
        'x':[10.]*8,'y':[1,1,1,1,100,1,1,1]})


def test_grouping_keeps_output_conflicts_without_target_based_deletion():
    df=data();cfg={'method':'input_bins','tolerances':{'x':1}}
    out,a=process_training(df,['x'],'y',cfg)
    assert len(out)==1 and out.y.iloc[0]==1
    assert a['retained_source_rows']==6 and a['groups'][0]['target_max']==100
    assert a['maximum_group_target_span']==99
    pd.testing.assert_frame_equal(df,data())


def test_never_crosses_devices_gaps_states_or_zero_regimes():
    df=pd.concat([data(),data().assign(object_id='b')],ignore_index=True)
    df['state']=1;df.loc[4:7,'state']=2
    out,a=process_training(df,['x','state'],'y',{'method':'input_bins','state_features':['state'],'tolerances':{'x':1,'state':1}})
    for group in a['groups']:
        source=df.loc[list(map(int,group['source_rows']))]
        assert source.object_id.nunique()==1 and source.state.nunique()==1
    df=data();df.loc[4:,'timestamp']+=pd.Timedelta(days=1)
    out,a=process_training(df,['x'],'y',{'method':'input_bins'})
    assert len(out)==2


def test_no_target_grouping_invalid_config_and_empty_result():
    with pytest.raises(ValueError):parse_spec({'method':'unknown'})
    with pytest.raises(ValueError):parse_spec({'tolerances':{'x':0}})
    with pytest.raises(ValueError):process_training(data(),['x'],'y',{'state_features':['y']})
    out,a=process_training(data().iloc[:1],['x'],'y',{'method':'steady'})
    assert out.empty and a['retention_rate']==0


def test_training_baseline_no_fallback_and_window_boundaries():
    df=data();df.loc[0,'x']=np.inf
    out,a=process_training(df,['x'],'y',{'method':'raw'})
    assert len(out)==7 and a['excluded_counts']['nonfinite_input_or_target']==1
    json.dumps(a,allow_nan=False)
    out,a=process_training(data(),['x'],'y',{'method':'time_median','window_seconds':3600})
    assert len(out)==2


def test_historical_champion_survives_regressed_round():
    from thermoforge_v2.evolution import historical_parents
    def j(i,rmse):return {'id':i,'status':'completed','model':{'content_hash':i},'metrics':{'RMSE':rmse},'failed_cases':0,'unknown_cases':15}
    rounds=[{'run_id':'one','archive':{'jobs':[j('best',1),j('other',3)]}},
            {'run_id':'two','archive':{'jobs':[j('new',2)]}}]
    assert historical_parents(rounds,2)[0]=={'run_id':'one','job_id':'best'}


def test_preprocessing_feedback_survives_but_arbitrary_surfaces_do_not():
    from thermoforge_v2.evidence_projection import safe_feedback
    value={'diagnostics':{'train':{'preprocessing':{'scope':'train_only','output_rows':10,'A':{'RMSE':0}}}}}
    p=safe_feedback(value)['diagnostics']['train']['preprocessing']
    assert p['output_rows']==10 and 'A' not in p


def test_ui_preview_and_apply_to_new_research(monkeypatch):
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest
    from thermoforge_research.preprocessing import summary
    import thermoforge_v2.processing_preview as preview_module
    _,audit=process_training(data(),['x'],'y',{'method':'raw'})
    monkeypatch.setattr(preview_module,'preview',lambda *args:{'summary':summary(audit),
        'group_examples':audit['groups'][:2],'model_parameter':{'tf_preprocessing':'{"method":"raw"}'}})
    client=SimpleNamespace(get_run=lambda rid:{'run':{}})
    def page(client):
        from thermoforge_webui.screens.processing import render_processing
        render_processing(client,[{'run_id':'test','config':{'goal_id':'test'}}])
    app=AppTest.from_function(page,args=(client,),default_timeout=20).run()
    next(b for b in app.button if b.label=='预览处理影响').click().run()
    assert not app.exception
    assert next(m for m in app.metric if m.label=='原始训练行数').value=='8'
    next(b for b in app.button if b.label=='将此方案用于新研究').click().run()
    assert app.session_state['v2_processing_requirement']['tf_preprocessing']=='{"method":"raw"}'
