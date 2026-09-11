"""Preview frozen training data only; no changes to views or held-out surfaces."""
import pandas as pd
from thermoforge_data.views import materialize_view
from thermoforge_research.preprocessing import process_training, summary, ProcessingSpec


def training_frame(ctx, run):
    protocol=run['protocol'];view=protocol['view_definition']
    materialized=materialize_view(ctx.vault,view,ctx.view_cache_root)
    if materialized.view_hash != protocol['view_hash']:
        raise ValueError('Frozen view fingerprint changed')
    df=materialized.table.to_pandas()
    lo,hi=map(pd.Timestamp,protocol['split_boundaries']['train_range'])
    held=protocol.get('validation',{}).get('equipment_holdout',{}).get('holdout_objects',[])
    train=df[(df.timestamp>=lo)&(df.timestamp<hi)&~df.object_id.isin(held)]
    return train,view['features'],view['target']


def preview(ctx, run, config):
    frame,features,target=training_frame(ctx,run)
    _,audit=process_training(frame,features,target,config)
    return {'ok':True,'summary':summary(audit),'group_examples':sorted(audit['groups'],
        key=lambda g:g['target_max']-g['target_min'],reverse=True)[:8],
        'model_parameter':{'tf_preprocessing':ProcessingSpec.model_validate(config).model_dump_json()},
        'note':'Fit-time option only. Freeze model and validation for comparisons; do not infer certification.'}
