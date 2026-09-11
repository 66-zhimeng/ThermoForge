import json
import streamlit as st
from thermoforge_research.preprocessing import ProcessingSpec


def render_processing(client, runs):
    st.subheader('训练数据处理')
    st.write('先预览训练样本的变化，再将处理配置用于实验。所有方案使用同一份原始有效验证样本，边界测试不随筛选减少。')
    if not runs:
        st.info('请先建立研究目标与研究运行，以固定训练时间范围。');return
    options={r['run_id']:f"{r['config']['goal_id']} · {r['run_id']}" for r in runs}
    with st.form('processing_preview'):
        rid=st.selectbox('数据与评价协议来源',list(options),format_func=options.get)
        method=st.selectbox('数据处理方法',['raw','steady','time_median','input_bins'],format_func=lambda x:{
            'raw':'A 原始基线','steady':'B 稳态筛选','time_median':'C 稳态＋时间中位数','input_bins':'D 稳态＋相近入口分组'}[x])
        cols=st.columns(3)
        window=cols[0].number_input('窗口秒数',1,86400,3600)
        gap=cols[1].number_input('最大连续采样间隔（秒）',1,86400,1800)
        samples=cols[2].number_input('稳态窗口最少样本数',2,1000,3)
        tolerance=st.text_area('入口绝对容差 JSON（空则按训练范围的10%）','{}')
        states=st.text_input('已知状态输入列（逗号分隔，可空）')
        submit=st.form_submit_button('预览处理影响')
    config={'method':method,'window_seconds':window,'max_gap_seconds':gap,'min_samples':samples}
    if submit:
        try:
            from thermoforge_webui.context import tool_context
            from thermoforge_v2.processing_preview import preview
            config.update(tolerances=json.loads(tolerance),state_features=[x.strip() for x in states.split(',') if x.strip()])
            config=ProcessingSpec.model_validate(config).model_dump(mode='json')
            with st.spinner('只分析冻结训练集…'):
                result=preview(tool_context(),client.get_run(rid)['run'],config)
            st.session_state['processing_preview_result']=result
        except Exception as exc: st.error(str(exc))
    result=st.session_state.get('processing_preview_result')
    if result:
        s=result['summary'];cols=st.columns(3)
        cols[0].metric('原始训练行数',s['input_rows']);cols[1].metric('处理后训练行数',s['output_rows']);cols[2].metric('原始样本保留率',f"{s['retention_rate']:.1%}")
        st.write('已预览配置');st.json(s['config'])
        st.write('排除原因');st.json(s['excluded_counts'])
        st.write('工况覆盖');st.dataframe(s['coverage'])
        st.write('输出冲突最大的分组（仍保留，不按标签删除）');st.dataframe(result['group_examples'])
        st.write('用于模型方案的 hyperparameters 字段');st.code(json.dumps(result['model_parameter'],ensure_ascii=False,indent=2),language='json')
        st.caption('将此字段合并进实验 ModelSpec.hyperparameters，或让 AI 使用 research_preprocessing_preview 后提交模型方案。仅预览不会启动研发。')
        st.download_button('下载处理预览',json.dumps(result,ensure_ascii=False,indent=2),file_name='processing-preview.json')
        if st.button('将此方案用于新研究'):
            st.session_state['v2_processing_requirement'] = result['model_parameter']
            st.success('已带入「新建研究」。共同基线将使用此配置；自主研发要求会附带方案，候选可登记新的处理假设进行对照。')
    from thermoforge_webui.context import tool_context
    root=tool_context().artifacts_root/'preprocessing_comparison'
    for path in sorted(root.glob('*/summary.json'),reverse=True)[:5]:
        report=json.loads(path.read_text(encoding='utf-8'))
        if report.get('superseded_by'): continue
        if report['source_run'] not in options: continue
        with st.expander('固定模型对照：'+path.parent.name):
            st.dataframe(report['comparison'],hide_index=True)
            st.caption(report['note'])
            st.download_button('导出对照结果',json.dumps(report,ensure_ascii=False,indent=2),file_name=path.parent.name+'.json',key=str(path))
