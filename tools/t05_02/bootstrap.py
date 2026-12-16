"""Verified CPU checkpoint lineage transition; never writes a T04 artifact."""
import copy
import csv
from pathlib import Path
import torch
import numpy as np
from . import common as c

NAMES=('backbone','adapter','heads')
RATES=(2.5e-6,2.5e-5,2.5e-5)


def restart_scheduler_state():
    params=[torch.nn.Parameter(torch.zeros(1)) for _ in NAMES]
    opt=torch.optim.AdamW([{'params':[p],'lr':lr} for p,lr in zip(params,RATES)])
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=4,threshold=1e-4,threshold_mode='rel',min_lr=1e-8,eps=1e-8,cooldown=0).state_dict()


def validate_state(s, epoch, *, production=True, arm='exact'):
    required={'resume_schema','epoch','model_state_dict','optimizer_state_dict','scheduler_state_dict','scaler_state_dict','rng_state','best_metric','best_epoch','stagnant','metrics_row','metrics_columns','sampler_protocol','stopped','metric_mode','manifest_sha256','config_sha256'}
    c.require(required<=s.keys() and s['resume_schema']==1 and s['epoch']==epoch,'Invalid checkpoint schema/epoch')
    c.require(s['scaler_state_dict'] is None and s['metric_mode']=='max' and s['stopped'] is False and s['sampler_protocol']=='deterministic_per_epoch_seed_v1','Invalid runtime state')
    c.require(1<=s['best_epoch']<=epoch and s['stagnant']==epoch-s['best_epoch'] and 0<=s['best_metric']<=1,'Invalid selection state')
    c.require(set(s['rng_state'])=={'python','numpy','torch_cpu','torch_cuda'},'Incomplete RNG')
    opt=s['optimizer_state_dict']; groups=opt['param_groups']; slots=opt['state']
    c.require(len(groups)==3,'Optimizer group count')
    ids=[i for g in groups for i in g['params']]
    c.require(len(ids)==len(set(ids)) and set(ids)==set(slots),'Optimizer slot mapping')
    if production:
        c.require([len(g['params']) for g in groups]==[199,2,4] and len(s['model_state_dict'])==205,'Model/group count')
        c.require(sum(t.numel() for t in s['model_state_dict'].values())==85808664,'Parameter count')
        c.require(isinstance(s['rng_state']['torch_cuda'],list) and len(s['rng_state']['torch_cuda'])==1,'CUDA RNG topology')
        c.require(all(t.dtype==torch.float32 for t in s['model_state_dict'].values()),'Model dtype mismatch')
    for name,g in zip(NAMES,groups):
        c.require(g.get('name')==name and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8 and g['weight_decay']==.01 and not g['amsgrad'],'AdamW settings')
        c.require(0<g['lr']<=1e-4,'Invalid LR')
    for slot in slots.values():
        c.require(set(slot)=={'step','exp_avg','exp_avg_sq'},'AdamW slots missing')
        if production: c.require(float(slot['step'])==epoch*1400,'Optimizer step mismatch')
        c.require((slot['exp_avg_sq']>=0).all().item(),'Negative second moment')
        c.require(slot['exp_avg'].shape==slot['exp_avg_sq'].shape,'AdamW shape mismatch')
        c.require(all(torch.isfinite(t).all().item() for t in slot.values()),'Nonfinite optimizer state')
    c.require(all(torch.isfinite(t).all().item() for t in s['model_state_dict'].values()),'Nonfinite model')
    sch=s['scheduler_state_dict']; c.require(isinstance(sch,dict),'Missing scheduler')
    expected=restart_scheduler_state()
    for k in ('mode','factor','patience','threshold','threshold_mode','min_lrs','eps','cooldown'):
        c.require(sch[k]==expected[k],'Scheduler setting mismatch: '+k)
    c.require(sch['last_epoch']==(epoch-80 if arm=='restart25' else epoch),'Scheduler epoch mismatch')
    c.require(sch['_last_lr']==[g['lr'] for g in groups],'Scheduler/optimizer LR mismatch')


def transition(s, arm, manifest_hash, config_hash, *, production=True):
    validate_state(s,80,production=production)
    c.require(arm in ('exact','restart25'),'Unknown arm')
    # Shallow copy tensors (never mutate them); isolate optimizer metadata.
    result=dict(s); result['optimizer_state_dict']=dict(s['optimizer_state_dict'])
    result['optimizer_state_dict']['param_groups']=copy.deepcopy(s['optimizer_state_dict']['param_groups'])
    if arm=='restart25':
        for group,rate in zip(result['optimizer_state_dict']['param_groups'],RATES): group['lr']=rate
        result['scheduler_state_dict']=restart_scheduler_state()
    result.update(manifest_sha256=manifest_hash,config_sha256=config_hash)
    validate_state(result,80,production=production,arm=arm)
    return result


def parent_state(child):
    child=Path(child); parent=c.load(child/'parent_provenance.json'); pin=parent['pins']; path=Path(parent['terminal'])
    seed=c.load(child/'run_manifest.json')['seed']; c.require(pin==c.plan()['parents'][str(seed)],'Unapproved parent pin')
    rid=f't04-07-clip-s4-e3-seed{seed}-ce-physical-mae-lambda0p5-prod-v1'
    expected=Path(pin['config']['output_root'])/'clip/S4/E3'/f'seed-{seed}'/rid/'sessions/session-001/checkpoints/epoch_000080.pth'
    c.require(path.resolve()==expected.resolve(),'Wrong parent terminal path')
    run=Path(parent['run_directory']); c.require(run.resolve()==expected.parents[3].resolve(),'Wrong parent run directory')
    for filename,key in [('run_manifest.json','manifest_sha256'),('config.resolved.json','config_sha256'),('moment_epoch_metrics.csv','history_sha256')]:
        c.require(c.sha(c.inside(run,filename))==pin[key],'Historical artifact changed: '+filename)
    c.require(c.tree(run/'source')==parent['source_hashes'],'Historical source changed')
    c.require(c.sha(Path(parent['best']))==pin['best_sha256'],'Historical best changed')
    c.require(c.sha(path)==pin['terminal_sha256'],'Parent checkpoint checksum mismatch')
    s=torch.load(path,map_location='cpu',weights_only=False)
    c.require(s['manifest_sha256']==pin['manifest_sha256'] and s['config_sha256']==pin['config_sha256'],'Parent checkpoint identity')
    c.require(s['best_epoch']==pin['best_epoch'] and s['best_metric']==parent['best_metric'],'Parent selection mismatch')
    with (child/'history_prefix.csv').open(newline='') as f:
        reader=csv.DictReader(f); rows=list(reader)
        c.require(reader.fieldnames==s['metrics_columns'] and rows[-1]=={k:str(s['metrics_row'][k]) for k in reader.fieldnames},'Parent history mismatch')
    return s


def equal_state(a,b):
    """Value/shape/dtype exact comparison, including NumPy and RNG tuples."""
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return type(a)==type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b
