import re
from pathlib import Path
import math
from .audit_provenance import read_csv, read_json, sha
from .metrics import require

def recover(record):
    role=record['role']; run=Path(record['run_directory']); cp=Path(record['checkpoint'])
    match=re.fullmatch(r'best_epoch_(\d+)\.pth',cp.name); require(match is not None,'Invalid checkpoint filename')
    epoch=int(match.group(1)); is_joint=role.endswith('_joint')
    path=run/('moment_epoch_metrics.csv' if is_joint else 'single_head_epoch_metrics.csv')
    rows=read_csv(path); epochs=[int(r['epoch']) for r in rows]
    require(len(epochs)==len(set(epochs)) and epoch in epochs,'Missing or duplicate history epoch')
    require(sorted(epochs)==list(range(1,len(epochs)+1)),'Non-contiguous history')
    require(len(epochs)==(80 if is_joint else 200),'Unexpected epoch budget')
    row=rows[epochs.index(epoch)]; selector='val_joint_accuracy' if is_joint else 'val_macro_f1'
    require(float(row[selector])>=max(float(r[selector]) for r in rows)-1e-12,'Selected epoch disagrees with history selector')
    best=max(float(t[selector]) for t in rows)
    require(epoch==min(int(r['epoch']) for r in rows if float(r[selector])==best), 'Selected checkpoint is not earliest maximum')
    if record.get('checkpoint_best_validation_metric') is not None:
        require(math.isclose(float(row[selector]),float(record['checkpoint_best_validation_metric']),rel_tol=1e-8,abs_tol=1e-8),'Checkpoint best metric mismatch')
    cfg=read_json(record['config_path'])
    out=dict(record,selected_epoch=epoch,completed_epochs=len(rows),selection_metric=selector,history_path=str(path),history_sha256=sha(path),architecture=role.split('_')[0],task=role.split('_',1)[1])
    # Preserve resolved loss settings verbatim; do not infer lambda from filenames.
    import json
    def scan(obj,prefix=''):
        found={}
        if isinstance(obj,dict):
            for k,v in obj.items():
                key=f'{prefix}.{k}' if prefix else k
                if 'loss' in k.lower() or 'lambda' in k.lower(): found[key]=v
                elif isinstance(v,dict): found.update(scan(v,key))
        return found
    out['loss_config_json']=json.dumps(scan(cfg),sort_keys=True)
    spec=cfg.get('moment_loss') or cfg.get('loss') or {}
    extra=run/'loss_ablation_manifest.json'
    if not is_joint and extra.is_file():
        spec=read_json(extra).get('loss') or spec
        out['loss_manifest_path']=str(extra)
        out['loss_manifest_sha256']=sha(extra)
    out['loss_spec_json']=json.dumps(spec,sort_keys=True)
    if isinstance(spec,dict):
        for k,v in spec.items():
            if isinstance(v,(str,int,float,bool)) or v is None: out['loss_spec_'+k]=v
    for key,value in row.items():
        if key=='epoch': continue
        if value is None or value=='': out['history_'+key]=None
        else:
            v=float(value); require(math.isfinite(v),f'Nonfinite history {key}'); out['history_'+key]=v
    for k in ('history_train_loss','history_val_loss'): require(out.get(k) is not None,f'Missing {k}')
    return out
