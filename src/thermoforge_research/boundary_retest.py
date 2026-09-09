"""Append-only development retests of explicitly identified saved artifacts."""
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import uuid
import pandas as pd
from thermoforge_runtime.artifact import load_model_artifact
from thermoforge_research.diagnostics import run_device_boundaries, residual_diagnostics
from thermoforge_research.metrics import compute_metrics
from thermoforge_v2.evidence_projection import safe_feedback


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def retest_fan(run_dir, track_id, experiment_id):
    run_dir = Path(run_dir).resolve()
    if track_id not in {'candidate-1', 'candidate-2'} or experiment_id != 'EXP-0002':
        raise ValueError('This operator replay is scoped to the two authorized fan candidates')
    root = run_dir / 'tracks' / track_id / 'research'
    exp = root / 'experiments' / experiment_id
    before = {str(p.relative_to(exp)): file_hash(p) for p in exp.rglob('*') if p.is_file()}
    spec = json.loads((exp/'spec.json').read_text(encoding='utf-8'))
    view = spec['view_definition']
    if view['features'] != ['status_frequency'] or view['target'] != 'power' or view['scope']['object_model'] != 'cooling_tower_fan.v1':
        raise ValueError('Unexpected frozen fan view')
    caches = [p.parent for p in (root/'view_cache').glob('*/view.json')
              if json.loads(p.read_text(encoding='utf-8'))['definition'] == view]
    if len(caches) != 1:
        raise ValueError('Frozen cache missing or ambiguous')
    split = json.loads((exp/'split.json').read_text(encoding='utf-8'))
    model = load_model_artifact(exp/'model')
    diagnostics = {}
    for surface in ('train', 'validate'):
        lo, hi = map(pd.Timestamp, split[surface+'_range'])
        # Parquet predicate reads only the already designated development range.
        frame = pd.read_parquet(caches[0]/'data.parquet', filters=[('timestamp', '>=', lo), ('timestamp', '<=', hi)])
        if len(frame) != split['counts'][surface]:
            raise ValueError('Frozen split count mismatch')
        raw_count = len(frame)
        frame = frame.dropna(subset=['status_frequency', 'power'])
        predicted = model.predict(frame[['object_id', 'timestamp', 'status_frequency']])
        part = dict(metrics=compute_metrics(frame.power, predicted, y_floor=spec['y_floor']).to_dict()['metrics'],
                    diagnostics=residual_diagnostics(frame, frame.power, predicted, view['features']),
                    n_samples=len(frame), reason=f'Frozen runner dropna policy: {raw_count-len(frame)} incomplete rows excluded; no filling')
        if surface == 'train':
            part['boundary_probe'] = run_device_boundaries(model, frame, view['features'], 'power', component_type='fan')
        diagnostics[surface] = part
    after = {str(p.relative_to(exp)): file_hash(p) for p in exp.rglob('*') if p.is_file()}
    if before != after:
        raise RuntimeError('Historical artifact changed during replay')
    identifier = 'RETEST-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
    record = dict(schema='boundary-retest.v1', id=identifier, run_id=run_dir.name,
                  track_id=track_id, experiment_id=experiment_id, created_at=datetime.now(timezone.utc).isoformat(),
                  dataset_ref=view['dataset'], view_sha256=file_hash(caches[0]/'view.json'),
                  data_sha256=file_hash(caches[0]/'data.parquet'), artifact_hashes=before,
                  executor_sha256=file_hash(inspect.getsourcefile(run_device_boundaries)),
                  replay_code_sha256=file_hash(__file__),
                  historical_files_unchanged=True, certified=False,
                  result=safe_feedback(dict(feedback_surface='validate', experiment_id=experiment_id, diagnostics=diagnostics)))
    destination = root/'boundary_retests'/experiment_id/(identifier+'.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return destination, record


def load_retests(root, run_id, track_id, experiment_id=None):
    """Read only operator-owned supplemental files under this track's root."""
    rows = []
    for path in sorted((Path(root)/'boundary_retests').glob('*/*.json')):
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('run_id') != run_id or value.get('track_id') != track_id:
            continue
        if experiment_id is not None and value.get('experiment_id') != experiment_id:
            continue
        rows.append({**{k:value[k] for k in ('id', 'run_id', 'track_id', 'experiment_id', 'created_at')},
                     'result': safe_feedback(value.get('result'))})
    return sorted(rows, key=lambda r: r['created_at'], reverse=True)


def write_retest_report(records, directory, stem):
    """Export supplemental results only; no automatic evaluation or old-report writes."""
    from thermoforge_v2.reports import render_html, render_markdown
    sections = []
    for record in records:
        result = safe_feedback(record['result'])
        diagnostics = result['diagnostics']
        summary = diagnostics['train']['boundary_summary']
        sections.append(dict(title=f"{record['track_id']} / {record['experiment_id']}", paragraphs=[
            f"复测身份：{record['id']}；原模型哈希：{record.get('artifact_hashes', {}).get('model/model.json', '见原始记录')}。",
            '仅执行原冻结 train/validate；原实验文件不变，无重训，无填补，无新最终留出评估。',
            '失败规则：'+', '.join(summary['failed_rules'])+'；其余规则未知，未认证。',
            '响应形状：'+json.dumps(summary.get('response_shape'), ensure_ascii=False)],
            rows=[{'数据面':surface, **part['metrics'], **part['diagnostics']['all']}
                  for surface, part in diagnostics.items()]))
        sections.append(dict(title='问题定位 · '+record['track_id'], paragraphs=[], rows=[
            {**r, 'actual':json.dumps(r['actual'],ensure_ascii=False), 'input':json.dumps(r['input'],ensure_ascii=False)}
            for r in summary['issues']]))
        for surface, part in diagnostics.items():
            for feature, value in part['diagnostics']['features'].items():
                sections.append(dict(title=f'{record["track_id"]} · {surface} · {feature} 区间误差',
                                     paragraphs=[], rows=value['residual_bins']))
        for rule, value in diagnostics['train']['boundary_probe']['rules'].items():
            if value['cases']:
                sections.append(dict(title=f'{record["track_id"]} · {rule} 实际用例', paragraphs=[], rows=[
                    {k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in case.items()}
                    for case in value['cases']]))
    report = dict(title='真实风机候选追加边界复测', run_id=records[0]['run_id'],
                  generated_at=datetime.now(timezone.utc).isoformat(), status='not_certified', sections=sections)
    directory=Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for ext, body in [('json',json.dumps(report,ensure_ascii=False,indent=2)),('md',render_markdown(report)),('html',render_html(report))]:
        with (directory/(stem+'.'+ext)).open('x',encoding='utf-8') as stream:
            stream.write(body)
    return report
