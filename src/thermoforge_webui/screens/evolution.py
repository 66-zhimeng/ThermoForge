"""Human-readable round ledger; no model code or holdout metrics in the UI tables."""
import json
from uuid import uuid4
import streamlit as st


def render_evolution(client, runs):
    st.subheader('分轮演化研发')
    st.write('每轮5个方向，每方向最多5次实验；五个视角交叉评审，保留2—3个方案，再派生下一轮。')
    st.caption('失败实验计数；预算不足可提前结束。未知边界不算通过，轮次筛选不使用最终留出。')
    ordinary=[r for r in runs if not r.get('config',{}).get('round_campaign_id')]
    if ordinary:
        choices={r['run_id']:f"{r['config']['goal_id']} · {r['run_id']}" for r in ordinary}
        with st.form('evolution_create'):
            base=st.selectbox('继承目标、数据与评价协议',list(choices),format_func=choices.get)
            name=st.text_input('计划名称','设备模型分轮演化')
            unlimited=st.checkbox('不限制 token 预算（仍记录用量）',value=False)
            cols=st.columns(3)
            rounds=cols[0].number_input('最多轮数',1,20,3)
            total=cols[1].number_input('整个计划 token 上限',100000,100000000,10000000,100000)
            per_round=cols[2].number_input('每轮 token 上限（含评审）',100000,100000000,3000000,100000)
            keep=st.selectbox('每轮保留方案数',[3,2])
            start=st.form_submit_button('启动分轮研发')
        if start:
            try:
                result=client.campaign_create(base_run_id=base,name=name,max_rounds=int(rounds),
                    total_tokens=int(total),round_tokens=int(per_round),keep=keep,unlimited_tokens=unlimited,idempotency_key=uuid4().hex)
                st.session_state['campaign_selected']=result['id'];st.success('研发计划已启动');st.rerun()
            except Exception as exc: st.error(str(exc))
    if st.button('刷新轮次记录'): st.rerun()
    campaigns=client.campaign_list()
    if not campaigns:
        st.info('还没有分轮研发计划。启动后会在此保留每次实验、评审意见和模型来源。');return
    options={c['id']:c['request']['name']+' · '+c['id'] for c in campaigns}
    if st.session_state.get('campaign_selected') not in options: st.session_state['campaign_selected']=next(iter(options))
    identity=st.selectbox('研发计划',list(options),format_func=options.get,key='campaign_selected')
    doc=client.campaign_get(identity)
    labels={'running':'进行中','paused':'已暂停','needs_input':'需要处理','completed':'已结束',
            'cancelled':'已取消','budget_exhausted':'预算耗尽'}
    budget_label='不限制' if doc['request'].get('unlimited_tokens') else format(doc['request']['total_tokens'],',')
    st.write(f"状态：{labels.get(doc['status'],doc['status'])} · 累计用量：{doc['tokens_used']:,} / {budget_label} token")
    if doc.get('error'): st.warning(doc['error'])
    if doc.get('stop_reason'): st.info(doc['stop_reason'])
    from thermoforge_v2.evolution import historical_parents
    elite=historical_parents(doc['rounds'],doc['request']['keep'])
    if elite:
        st.write('历史保留方案（跨全部轮次）：'+ '、'.join(p['job_id'] for p in elite))
    columns=st.columns(3)
    for col,action,label in zip(columns,['pause','resume','cancel'],['暂停计划','继续计划','取消后续轮次']):
        if col.button(label,disabled=doc['status'] in {'completed','cancelled','budget_exhausted'}):
            try: client.campaign_control(identity,action);st.rerun()
            except Exception as exc: st.error(str(exc))
    st.download_button('导出全部轮次记录',json.dumps(doc,ensure_ascii=False,indent=2),file_name=identity+'.json',mime='application/json')
    edges=[]
    for row in doc['rounds']:
        archive=row.get('archive',{})
        with st.expander(f"第{row['index']}轮 · {row['status']} · {row['run_id']}",expanded=True):
            st.markdown(f"[查看本轮研究运行](/research_v2?run_id={row['run_id']})")
            st.caption('打开后选择「运行与报告」，已定位本轮运行。')
            if row['parents']:
                st.write('继承的研究方案：'+ '、'.join(p['job_id'] for p in row['parents']))
            if not archive:
                st.info('本轮尚未归档，可在运行与报告中查看进行中的实验。');continue
            st.write(f"本轮 token：{archive['tokens_used']:,}；交叉评审：{len(archive['reviews'])}/5")
            st.dataframe([{'实验':j['id'],'方向':j['track_id'],'状态':j['status'],
                           '模型':(j.get('model') or {}).get('lab_ref') or ((j.get('model') or {}).get('spec') or {}).get('estimator'),
                           'RMSE':j['metrics'].get('RMSE'),'R²':j['metrics'].get('R2'),
                           '边界失败':j['failed_cases'],'边界未知':j['unknown_cases'],
                           '保留':j['id'] in archive['selected_jobs']} for j in archive['jobs']],hide_index=True)
            st.write('各方向最优与最后实验');st.dataframe(archive.get('best_and_last',[]),hide_index=True)
            for review in archive['reviews']:
                st.markdown('**'+review['facet']+' · '+review['track_id']+'**')
                st.write(review['critique']);st.caption('依据：'+', '.join(review['evidence_ids']))
                for direction in review['directions']:
                    st.write('下一假设：'+direction['hypothesis']);st.write('反证条件：'+direction['falsification'])
            st.caption(archive['selection_note'])
            for parent in row['parents']:
                for job in archive['jobs']:
                    edges.append((parent['job_id'],job['id']))
            for job in archive['jobs']:
                edges.extend((p,job['id']) for p in job['parent_job_ids'])
    if edges:
        st.write('研究模型来源（跨轮边表示继承候选集合，并非每个模型都采用全部父模型）')
        st.graphviz_chart('digraph G { rankdir=LR; '+ ' '.join(f'"{a}" -> "{b}";' for a,b in edges)+' }')
