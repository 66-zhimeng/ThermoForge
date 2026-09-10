import copy
from types import SimpleNamespace
import pytest
from thermoforge_v2.evolution import CampaignManager, CampaignStore, select_parents, peer_tool, round_context
from thermoforge_v2.store import RunStore
from thermoforge_v2.contracts import RunConfig


@pytest.fixture
def service(tmp_path):
    store=RunStore(tmp_path/'v2')
    protocol={'fingerprint':'fixed'}
    base=store.create_run({'goal_id':'RG-0001','dataset_ref':'D@rev_0001'},protocol,'base')
    launched=[]
    obj=SimpleNamespace(store=store,engine=SimpleNamespace(launch=lambda rid:launched.append(rid)),
        loop=SimpleNamespace(call_soon_threadsafe=lambda fn,rid:fn(rid)),
        prepare=lambda cfg:{'ready':True,'config':RunConfig(**cfg).model_dump(mode='json'),'protocol':protocol},
        control=lambda rid,action:store.control(rid,action))
    obj.campaigns=CampaignManager(obj);obj.base=base;obj.launched=launched
    return obj


def create(service,**kwargs):
    return service.campaigns.create(service.base['run_id'],'test',idempotency_key='campaign',**kwargs)


def complete_round(service,doc,reviews=True):
    rid=doc['rounds'][-1]['run_id'];store=service.store
    for i in range(1,6):
        tid=f'candidate-{i}';store.create_track(rid,tid,'candidate')
        j=store.add_record(rid,'jobs',{'status':'completed','result':{'feedback_surface':'validate',
             'metrics':{'RMSE':float(i)},'model':{'spec':{'category':'data','estimator':'ridge','hyperparameters':{'alpha':i}}}}},track_id=tid)
        if reviews:
            store.add_record(rid,'round_reviews',{'preferred_jobs':[j['id']],'evidence_ids':[j['id']],
                'facet':'test','critique':'observed','directions':[{'parent_job_id':j['id'],'hypothesis':'test hypothesis','falsification':'no improvement'}]},track_id=tid)
    store.update_run(rid,{'status':'completed','tokens_used':100000})


def test_rounds_archive_all_jobs_reviews_and_inherit_without_restarting(service):
    doc=create(service,max_rounds=2,total_tokens=1000000,round_tokens=500000)
    service.campaigns.tick(); doc=service.campaigns.store.get(doc['id'])
    run=service.store.get_run(doc['rounds'][0]['run_id'])
    assert run['config']['candidates']==5 and run['config']['max_experiments_per_track']==5
    assert run['config']['max_experiments']==25 and run['config']['repair_experiments_per_track']==0
    assert service.campaigns.create(service.base['run_id'],'test',max_rounds=2,total_tokens=1000000,round_tokens=500000,idempotency_key='campaign')['id']==doc['id']
    complete_round(service,doc)
    service.campaigns.tick(); doc=service.campaigns.store.get(doc['id'])
    assert len(doc['rounds'])==2 and len(doc['rounds'][0]['archive']['jobs'])==5
    assert len(doc['rounds'][1]['parents'])==3
    assert len(doc['rounds'][0]['archive']['reviews'])==5
    context=round_context(SimpleNamespace(store=service.store),doc['rounds'][1]['run_id'],'candidate-1')
    assert len(context['parents'])==3 and context['assigned_direction']
    restored=CampaignManager(service);restored.tick()
    assert len(service.launched)==2  # No duplicate round on restart.
    complete_round(service,doc);restored.tick()
    assert restored.store.get(doc['id'])['status']=='completed'


def test_missing_reviews_block_next_round_and_budget_is_not_raised(service):
    doc=create(service,total_tokens=200000,round_tokens=100000)
    service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    complete_round(service,doc,reviews=False);service.campaigns.tick()
    final=service.campaigns.store.get(doc['id'])
    assert final['status']=='needs_input' and len(final['rounds'])==1
    assert final['request']['total_tokens']==200000


def test_explicit_configuration_conflict_and_pause(service):
    doc=create(service)
    with pytest.raises(ValueError):create(service,max_rounds=4)
    service.campaigns.control(doc['id'],'pause');service.campaigns.tick()
    assert not service.launched
    service.campaigns.control(doc['id'],'resume');service.campaigns.tick()
    assert len(service.launched)==1


def test_peer_review_rejects_forged_evidence_and_before_phase(service):
    doc=create(service);service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    complete_round(service,doc,reviews=False)
    rid=doc['rounds'][0]['run_id'];engine=SimpleNamespace(store=service.store)
    with pytest.raises(ValueError):peer_tool(engine,rid,'candidate-1','research_round_evidence',{})
    service.store.update_run(rid,{'round_review_phase':True})
    with pytest.raises(ValueError):peer_tool(engine,rid,'candidate-1','research_round_review',{'evidence_ids':['fake']})
    evidence=peer_tool(engine,rid,'candidate-1','research_round_evidence',{})
    jid=evidence['jobs'][0]['id']
    args={'evidence_ids':[jid],'preferred_jobs':[jid],'critique':'metrics plus boundary limitations',
          'directions':[{'parent_job_id':jid,'hypothesis':'fit residual','falsification':'RMSE rises'}]}
    assert peer_tool(engine,rid,'candidate-1','research_round_review',args)['ok']
    assert peer_tool(engine,rid,'candidate-1','research_round_review',args)['duplicate']


def test_selection_keeps_best_not_last_and_does_not_certify():
    rows=[{'id':str(i),'status':'completed','model':{'content_hash':str(i)},'metrics':{'RMSE':rmse},
           'failed_cases':fail,'unknown_cases':15,'certified':False} for i,rmse,fail in [(1,2,2),(2,3,0),(3,10,0)]]
    assert select_parents(rows,[],2)==['1','2']
    assert all(not row['certified'] for row in rows)


def test_total_budget_stops_and_last_missing_review_is_visible(service):
    doc=create(service,total_tokens=100000,round_tokens=100000)
    service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    complete_round(service,doc);service.campaigns.tick()
    final=service.campaigns.store.get(doc['id'])
    assert final['status']=='budget_exhausted' and len(final['rounds'])==1
    assert final['tokens_used']==100000


def test_review_stage_runs_five_facets_and_preserves_track_status(service):
    import asyncio
    from thermoforge_v2.evolution import review_round
    doc=create(service);service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    complete_round(service,doc,reviews=False)
    rid=doc['rounds'][0]['run_id'];store=service.store
    store.update_run(rid,{'status':'running'})
    calls=[]
    async def turn(run_id,tid,prompt):
        assert store.get_run(run_id)['round_review_phase']
        with pytest.raises(Exception,match='评审期间'):
            store.reserve_job(run_id,tid,'fake',{},'test-review')
        calls.append(tid)
        jid=store.records(run_id,'jobs')[0]['id']
        peer_tool(engine,run_id,tid,'research_round_review',{'evidence_ids':[jid],
            'preferred_jobs':[jid],'critique':'evidence-based review',
            'directions':[{'parent_job_id':jid,'hypothesis':'new fit','falsification':'worse RMSE'}]})
    engine=SimpleNamespace(store=store,_can_continue=lambda *args:True,_turn=turn,
        sessions={(rid,f'candidate-{i}'):object() for i in range(1,6)})
    asyncio.run(review_round(engine,rid))
    assert len(calls)==5 and len(store.records(rid,'round_reviews'))==5
    assert not store.get_run(rid)['round_review_phase']
    assert len(round_context(engine,rid,'main')['this_round_reviews'])==5


def test_round_ledger_ui_create_and_show_evidence(service):
    from streamlit.testing.v1 import AppTest
    doc=create(service,max_rounds=1)
    service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    complete_round(service,doc);service.campaigns.tick()
    created=[]
    client=SimpleNamespace(campaign_list=service.campaigns.store.list,
        campaign_get=service.campaigns.store.get,
        campaign_create=lambda **kw:(created.append(kw) or service.campaigns.store.get(doc['id'])))
    def page(client,runs):
        from thermoforge_webui.screens.evolution import render_evolution
        render_evolution(client,runs)
    app=AppTest.from_function(page,args=(client,[service.base]),default_timeout=20).run()
    assert not app.exception
    assert len(app.dataframe)==2
    assert any('交叉评审：5/5' in m.value for m in app.markdown)
    next(b for b in app.button if b.label=='启动分轮研发').click().run()
    assert not app.exception and created[0]['max_rounds']==3
    assert created[0]['total_tokens']==10000000


def test_unlimited_campaign_ignores_token_caps_but_preserves_experiment_limits(service):
    from thermoforge_v2.track_budget import track_budget, track_limit
    doc=create(service,total_tokens=100000,round_tokens=100000,unlimited_tokens=True)
    service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    complete_round(service,doc)
    rid=doc['rounds'][0]['run_id']
    service.store.update_run(rid,{'tokens_used':20000000})
    run=service.store.get_run(rid)
    track=service.store.get_track(rid,'candidate-1')
    track['usage']={'total':{'totalTokens':20000000}}
    assert track_limit(run,track) is None
    assert not track_budget(run,track)['track_closing_for_tokens']
    with service.store._db() as db:
        reserve=service.store._report_reserve(db,run,[track])
    assert reserve['tokens_remaining'] is None and not reserve['closing_for_tokens']
    service.campaigns.tick();doc=service.campaigns.store.get(doc['id'])
    assert len(doc['rounds'])==2 and doc['tokens_used']==20000000
    run=service.store.get_run(doc['rounds'][1]['run_id'])
    assert run['config']['token_budget_unlimited']
    assert run['config']['max_experiments']==25
