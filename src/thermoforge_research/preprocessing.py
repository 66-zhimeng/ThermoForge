"""Training-only, auditable preprocessing. Never receives validation/holdout rows."""
import hashlib
import json
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

KEY = 'tf_preprocessing'


class ProcessingSpec(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    version: Literal[1] = 1
    method: Literal['raw', 'steady', 'time_median', 'input_bins'] = 'raw'
    window_seconds: int = Field(default=3600, ge=1, le=86400)
    max_gap_seconds: int = Field(default=1800, ge=1, le=86400)
    min_samples: int = Field(default=3, ge=2, le=1000)
    tolerances: dict[str, float] = Field(default_factory=dict)
    relative_tolerance: float = Field(default=.1, gt=0, le=1)
    state_features: list[str] = Field(default_factory=list)


def parse_spec(value=None):
    spec = ProcessingSpec.model_validate(json.loads(value) if isinstance(value, str) else value or {})
    if any(not np.isfinite(v) or v <= 0 for v in spec.tolerances.values()):
        raise ValueError('Input tolerances must be finite and positive')
    return spec


def process_training(frame, features, target, config=None):
    """Aggregate only input-defined groups; retain conflicts and exact source indices."""
    spec = parse_spec(config)
    if target in features or set(spec.tolerances)-set(features) or set(spec.state_features)-set(features):
        raise ValueError('Grouping and tolerances must use declared inlet features only')
    raw = frame.copy()
    if not raw.index.is_unique: raise ValueError('Training source indices must be unique')
    work = raw.copy()
    numeric = work[features+[target]].apply(pd.to_numeric, errors='coerce')
    valid = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    excluded = [{'source_row':str(i),'reason':'nonfinite_input_or_target'} for i in work.index[~valid]]
    work = work.loc[valid].copy()
    work[features+[target]] = numeric.loc[valid]
    coverage_before={f:{'before_min':float(work[f].min()) if len(work) else None,
                        'before_max':float(work[f].max()) if len(work) else None} for f in features}
    tolerances = {f:spec.tolerances.get(f, max(float(work[f].max()-work[f].min()),1e-9)*spec.relative_tolerance)
                  for f in features}
    groups = []
    if spec.method == 'raw':
        groups = [([i],g) for i,g in ((i,work.loc[[i]]) for i in work.index)]
    else:
        if 'object_id' not in work or 'timestamp' not in work:
            raise ValueError('Temporal preprocessing requires object_id and timestamp')
        work['timestamp'] = pd.to_datetime(work['timestamp'], utc=True, errors='raise')
        if work['timestamp'].isna().any(): raise ValueError('Missing timestamp')
        work = work.sort_values(['object_id','timestamp'],kind='stable')
        previous = work.groupby('object_id',sort=False).shift()
        dt = (work['timestamp']-previous['timestamp']).dt.total_seconds()
        changed = work['object_id'].ne(work['object_id'].shift()) | dt.gt(spec.max_gap_seconds)
        for f in spec.state_features:
            changed |= work[f].ne(previous[f])
        # Exact zero/nonzero inlet regimes must not be combined.
        for f in features:
            changed |= work[f].eq(0).ne(previous[f].eq(0))
        work['_segment'] = changed.cumsum()
        keep = pd.Series(False,index=work.index)
        for _,g in work.groupby('_segment',sort=False):
            indexed = g.set_index('timestamp')
            stable = np.ones(len(g),dtype=bool)
            for f in features:
                rolling=indexed[f].rolling(f'{spec.window_seconds}s',min_periods=spec.min_samples)
                stable &= ((rolling.max()-rolling.min()) <= tolerances[f]).to_numpy()
            keep.loc[g.index] = stable
        excluded += [{'source_row':str(i),'reason':'not_steady_or_insufficient_window'} for i in work.index[~keep]]
        work = work.loc[keep].copy()
        if spec.method == 'steady':
            groups = [([i],work.loc[[i]]) for i in work.index]
        else:
            keys=['object_id','_segment']
            if spec.method == 'time_median':
                work['_window'] = work['timestamp'].dt.floor(f'{spec.window_seconds}s')
                keys += ['_window']
            else:
                for n,f in enumerate(features):
                    col=f'_bin{n}';work[col]=np.floor(work[f]/tolerances[f]);keys.append(col)
            groups=[(list(g.index),g) for _,g in work.groupby(keys,sort=False,dropna=False)]
    rows, lineage = [], []
    for indices,g in groups:
        row=g.iloc[-1][raw.columns].copy()
        if spec.method in {'time_median','input_bins'}:
            for f in features+[target]: row[f]=float(g[f].median())
        rows.append(row)
        y=g[target].to_numpy(float)
        lineage.append({'output_row':len(rows)-1,'source_rows':[str(i) for i in indices],
            'count':len(g),'target_median':float(np.median(y)), 'target_min':float(y.min()),
            'target_max':float(y.max()),'target_p10':float(np.quantile(y,.1)),
            'target_p90':float(np.quantile(y,.9)), 'target_std':float(np.std(y)),
            'start':str(g['timestamp'].min()) if 'timestamp' in g else None,
            'end':str(g['timestamp'].max()) if 'timestamp' in g else None})
    out=pd.DataFrame(rows,columns=raw.columns).reset_index(drop=True)
    config_doc=spec.model_dump(mode='json')
    fingerprint=hashlib.sha256(json.dumps({'config':config_doc,'tolerances':tolerances},sort_keys=True).encode()).hexdigest()
    audit={'version':1,'scope':'train_only','config':config_doc,'fingerprint':fingerprint,
        'effective_tolerances':tolerances,'input_rows':len(raw),'retained_source_rows':sum(g['count'] for g in lineage),
        'output_rows':len(out),'retention_rate':(sum(g['count'] for g in lineage)/len(raw)) if len(raw) else 0,
        'excluded_counts':{reason:sum(x['reason']==reason for x in excluded) for reason in {x['reason'] for x in excluded}},
        'maximum_group_target_span':max((g['target_max']-g['target_min'] for g in lineage),default=0),
        'coverage':{f:{**coverage_before[f],
                        'after_min':float(out[f].min()) if len(out) else None,
                        'after_max':float(out[f].max()) if len(out) else None} for f in features},
        'groups':lineage,'excluded_rows':excluded,
        'note':'Input-defined groups only; target spread is retained, not a reason for deletion. Validation remains raw.'}
    return out,audit


def summary(audit):
    return {k:v for k,v in audit.items() if k not in {'groups','excluded_rows'}}
