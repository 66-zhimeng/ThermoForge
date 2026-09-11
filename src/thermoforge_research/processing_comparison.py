"""Fixed-model ablation using only frozen train/validate, never final holdout."""
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
from thermoforge_data.views import materialize_view
from thermoforge_research.preprocessing import process_training, summary
from thermoforge_research._child import _build_model, _load_lab_module, _fit, _model_frame, _seed_manifest, _write_json
from thermoforge_research.metrics import compute_metrics
from thermoforge_research.diagnostics import residual_diagnostics, run_device_boundaries, boundary_issue_summary
from thermoforge_v2.processing_preview import training_frame
from thermoforge_v2.device_constraints import evaluate_profile_constraints


def compare(ctx, store, run_id, job_id, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    run=store.get_run(run_id);p=run['protocol'];view=p['view_definition']
    job=next(j for j in store.records(run_id,'jobs') if j['id']==job_id)
    track=store.get_track(run_id,job['track_id'])
    source=Path(track['research_root'])/'experiments'/job['experiment_id']
    original=json.loads((source/'spec.json').read_text(encoding='utf-8'))
    model_spec=copy.deepcopy(original['experiment']['model'])
    seed=original['experiment']['runtime']['random_seed']
    train,features,target=training_frame(ctx,run)
    train=train.dropna(subset=features+[target])
    mv=materialize_view(ctx.vault,view,ctx.view_cache_root)
    df=mv.table.to_pandas();lo,hi=map(pd.Timestamp,p['split_boundaries']['validate_range'])
    held=p.get('validation',{}).get('equipment_holdout',{}).get('holdout_objects',[])
    validate=df[(df.timestamp>=lo)&(df.timestamp<hi)&~df.object_id.isin(held)].dropna(subset=features+[target])
    del df
    # Common steady subset is declared before any model results, target independent.
    frozen_tolerances={f:max(float(train[f].max()-train[f].min()),1e-9)*.1 for f in features}
    steady,_=process_training(validate,features,target,{'method':'steady','tolerances':frozen_tolerances})
    validation_hash=hashlib.sha256(pd.util.hash_pandas_object(validate,index=True).values.tobytes()).hexdigest()
    rows=[];report={'source_run':run_id,'source_job':job_id,'model':model_spec,'seed':seed,
        'protocol_fingerprint':p['fingerprint'],'validation_sha256':validation_hash,
        'validation_samples':len(validate),'steady_validation_samples':len(steady),
        'steady_tolerances_from_train':frozen_tolerances,'comparison':rows,
        'note':'固定模型与随机种子，仅改变训练处理；统一原始有效验证集及预先定义稳态子集。未评估最终留出；部分边界通过不是认证。'}
    for method in ['raw','steady','time_median','input_bins']:
        folder=output/method;folder.mkdir();started=time.time()
        try:
            _seed_manifest(seed)
            fit,audit=process_training(train,features,target,{'method':method})
            _write_json(folder/'preprocessing.json',audit)
            if fit.empty:raise ValueError('Empty processed training set')
            module=_load_lab_module(original,source)
            model=_build_model(model_spec,seed,lab_module=module)
            _fit(model,fit,fit[target].to_numpy(float),features)
            (folder/'model').mkdir();model.save(folder/'model')
            if (source/'model'/'lab_source.py').is_file():shutil.copy2(source/'model'/'lab_source.py',folder/'model'/'lab_source.py')
            predicted=np.asarray(model.predict(_model_frame(validate,features)),dtype=float)
            metrics=compute_metrics(validate[target].tolist(),predicted.tolist(),p['metrics'],y_floor=p.get('y_floor')).to_dict()['metrics']
            probe=run_device_boundaries(model,_model_frame(train,features),features,target,component_type='chiller_api')
            evaluate_profile_constraints(probe,original.get('device_snapshot'),model,_model_frame(train,features),target)
            boundary=boundary_issue_summary(probe)
            steady_metrics={}
            if len(steady):
                pred=np.asarray(model.predict(_model_frame(steady,features)),dtype=float)
                steady_metrics=compute_metrics(steady[target].tolist(),pred.tolist(),p['metrics'],y_floor=p.get('y_floor')).to_dict()['metrics']
            _write_json(folder/'result.json',{'preprocessing':summary(audit),'validate_metrics':metrics,
                'steady_validate_metrics':steady_metrics,'diagnostics':residual_diagnostics(validate,validate[target].to_numpy(float),predicted,features),
                'boundary_probe':probe,'boundary_summary':boundary})
            pred_frame=validate[['object_id','timestamp',target]].copy();pred_frame['prediction']=predicted
            pred_frame.to_parquet(folder/'validate_predictions.parquet',index=False)
            rows.append({'method':method,'status':'completed','train_rows':len(fit),'retention':audit['retention_rate'],
                'RMSE':metrics.get('RMSE'),'R2':metrics.get('R2'),'MAE':metrics.get('MAE'),
                'steady_RMSE':steady_metrics.get('RMSE'),'boundary_failed':boundary.get('failed_case_count'),
                'boundary_unknown':boundary.get('unknown_case_count'),'seconds':time.time()-started})
        except Exception as exc:
            rows.append({'method':method,'status':'failed','error':str(exc),'seconds':time.time()-started})
        _write_json(output/'summary.json',report)
    return report
