"""Read-only V2 artifact projection: run + track scope prevents EXP collisions."""
from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd
from . import experiments
from .reports import ReportDocument, Section, _experiment_section


def scoped_jobs(snapshot):
    tracks = {(t['run_id'], t['track_id']): t for t in snapshot.get('tracks', [])}
    result = []
    for job in snapshot.get('jobs', []):
        track = tracks.get((job.get('run_id'), job.get('track_id')), {})
        root = track.get('research_root')
        eid = job.get('experiment_id') or (job.get('result') or {}).get('experiment_id')
        # Missing track never falls back to the legacy experiment root.
        directory = Path(root) / 'experiments' if root else None
        if eid and Path(eid).name != eid:
            directory = None
        result.append({'key': f"{job.get('run_id')}/{job.get('track_id')}/{job['id']}",
                       'job': job, 'experiment_id': eid, 'root': directory,
                       'label': f"{job.get('run_id')} · {job.get('track_id')} · {eid or job['id']} · {job.get('status')}",
                       'backend': track.get('backend') or {}})
    return result


def job_detail(item):
    if not item['root'] or not item['experiment_id']:
        return None
    return experiments.load_detail(item['experiment_id'], root=item['root'])


def build_v2_report(items, *, title, subtitle='', include_charts=True):
    doc = ReportDocument(title=title, subtitle=subtitle,
                         generated_at=datetime.now(timezone.utc).isoformat(),
                         footer='V2 既有实验与工件只读导出；未触发新的训练或最终留出评价。候选未发布，仿真认证未确认。')
    doc.sections.append(Section(title='概览', paragraphs=[
        '本报告保留运行、轨迹和作业身份。训练完成不等于已发布或已通过设备边界认证。']))
    for item in items:
        job = item['job']
        detail = job_detail(item)
        section = _experiment_section(detail, include_charts) if detail else Section(
            title='实验工件暂不可用', paragraphs=['当前只有作业记录；没有从其他目录补用同名实验。'])
        section.title = item['label']
        section.key_values.update({'运行': job.get('run_id', ''), '轨迹': job.get('track_id', ''),
                                   '作业': job['id'], '交付状态': '候选，未发布；认证未确认'})
        for figure in section.figures:
            figure.key = item['key'] + '/' + figure.key
        for block in section.math_blocks:
            block.key = item['key'] + '/' + block.key
        result = job.get('result') or {}
        metrics = result.get('metrics') or {}
        if detail is None and metrics:
            section.table = pd.DataFrame([metrics])
        if result.get('error'):
            section.paragraphs.append('作业错误：' + str(result['error']))
        for name in ('diagnostics', 'boundary_probe', 'physics', 'extrapolation'):
            evidence = result.get(name)
            if evidence:
                section.paragraphs.append(f'**{name} 既有证据**')
                for key, value in evidence.items() if isinstance(evidence, dict) else [('result', evidence)]:
                    section.paragraphs.append(f'{key}：' + json.dumps(value, ensure_ascii=False))
        if detail:
            for surface, values in detail.surfaces.items():
                if values.get('boundary_probe'):
                    section.paragraphs.append(f'**{surface} 边界证据**')
                    for key, value in values['boundary_probe'].items():
                        section.paragraphs.append(f'{key}：' + json.dumps(value, ensure_ascii=False))
        doc.sections.append(section)
    return doc


def append_trace(document, trace):
    """Readable evidence appendix shared by HTML, Markdown and PDF."""
    section = Section(title='研发过程与预算', key_values={
        '运行': str(trace.get('run_id') or '—'),
        '已用 token': str(trace['tokens_used']) if trace.get('tokens_used') is not None else '未记录',
        '总预算': str(trace['token_budget']) if trace.get('token_budget') is not None else ('不限制' if trace.get('token_budget_unlimited') else '未记录'),
        '工具事件完整': '是' if trace.get('events_complete') else '否'},
        paragraphs=['以下为已保存的工具、来源、方案和决策证据，不是内部思维链。'])
    if trace.get('tracks'):
        section.extra_tables.append(('各研究轨迹额度与用量', pd.DataFrame(trace['tracks'])))
    if trace.get('tools'):
        section.extra_tables.append(('工具实际调用统计', pd.DataFrame(trace['tools'])))
    document.sections.append(section)
    for kind, title in [('sources','资料来源'), ('ideas','研究想法与依据'),
                        ('proposals','实验方案'), ('findings','实验发现'), ('decisions','研究决策')]:
        records = trace.get(kind) or []
        if not records:
            continue
        section = Section(title=title)
        for record in records:
            section.paragraphs.append('**' + str(record.get('title') or record.get('name') or record.get('id') or kind) + '**')
            # Keep full persisted evidence in legible labelled paragraphs, not a JSON dump.
            for key, value in record.items():
                if key in {'title','name'} or value is None:
                    continue
                if isinstance(value, (dict,list)):
                    value = json.dumps(value, ensure_ascii=False)
                section.paragraphs.append(f'{key}：{value}')
        document.sections.append(section)
