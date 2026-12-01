"""Continuation engine; CLI is deliberately read-only until Stage 3C authorization.

Runtime journal is separate from Stage 3A immutable preparation. No submission API.
"""
import argparse
import json
import math
from pathlib import Path
import importlib.metadata
import subprocess
import torch
from . import common as c
from . import checkpoints as ck
from .bootstrap import parent_state, transition, equal_state
from .validation_loader import loaders


def bootstrap_child(child):
    """Explicit CPU bootstrap API; caller must first verify prepared root and hold lock."""
    child=Path(child); base=ck.runtime(child)
    if base.exists():
        c.require(base.is_dir() and not base.is_symlink(),'Unsafe runtime directory')
        if list(base.glob('epoch_*')): return ck.recover(child)
    else: base.mkdir()
    policy=c.load(child/'continuation_policy.json'); s=parent_state(child)
    s=transition(s,policy['arm'],c.sha(child/'run_manifest.json'),c.sha(child/'config.resolved.json'))
    return ck.commit(child,s,{'kind':'bootstrap','training_performed':False,'runtime_source_hashes':engine_hashes(),'implementation_commit':subprocess.check_output(['git','-C',str(c.REPO),'rev-parse','HEAD'],text=True).strip()})


def engine_hashes():
    return {name:c.sha(Path(__file__).with_name(name)) for name in ('bootstrap.py','checkpoints.py','continuation.py','validation_loader.py')}


def verify_bootstrap(child):
    child=Path(child); records,_=ck.journal(child)
    c.require(records[0]['epoch']==80,'Missing bootstrap record')
    c.require(records[0]['telemetry']['runtime_source_hashes']==engine_hashes(),'Stage 3B runtime source changed')
    s=parent_state(child)
    expected=transition(s,records[0]['arm'],records[0]['manifest_sha256'],records[0]['config_sha256'])
    actual=torch.load(ck.runtime(child)/'epoch_000080/checkpoint.pth',map_location='cpu',weights_only=False)
    c.require(equal_state(expected,actual),'Persisted bootstrap state differs from approved transition')
    return dict(epoch=80,latest_epoch=records[-1]['epoch'],restart_applied=records[0]['restart_applied'],lr=[g['lr'] for g in actual['optimizer_state_dict']['param_groups']],scheduler_epoch=actual['scheduler_state_dict']['last_epoch'])


def environment_check(child):
    manifest=c.load(Path(c.load(Path(child)/'parent_provenance.json')['run_directory'])/'run_manifest.json')
    for name,version in manifest['packages'].items():
        c.require(importlib.metadata.version(name)==version,'Historical package mismatch: '+name)


def validate_runtime_source(child):
    """Verify historical runtime code and known generated package markers."""
    child = Path(child)

    generated_empty_initializers = {
        'data/__init__.py',
        'models/__init__.py',
        'train_utils/__init__.py',
    }

    empty_sha256 = (
        'e3b0c44298fc1c149afbf4c8996fb924'
        '27ae41e4649b934ca495991b7852b855'
    )

    for rel, digest in c.load(
        child / 'source_manifest.json'
    ).items():
        if not rel.endswith('.py'):
            continue

        snapshot = c.inside(child / 'source', rel)

        c.require(
            snapshot.is_file() and c.sha(snapshot) == digest,
            'Historical snapshot differs: ' + rel
        )

        path = c.inside(c.REPO, rel)

        if not path.exists():
            c.require(
                rel in generated_empty_initializers
                and digest == empty_sha256
                and snapshot.stat().st_size == 0,
                'Historical runtime source missing: ' + rel
            )
            continue

        c.require(
            path.is_file() and c.sha(path) == digest,
            'Historical runtime source differs: ' + rel
        )


def train_segment(child,target,*,authorization=None):
    """GPU execution intentionally locked until a later reviewed Stage 3C integration."""
    raise RuntimeError('Stage 3B does not authorize GPU execution; use engine function through reviewed Stage 3C integration')


def run_epochs(child,target,model,optimizer,scheduler,criterion,device,train_loader,val_loader,*,state,record_fn,run_epoch,telemetry_start,telemetry_fn,seed_loader,capture_rng,restore_rng,production=True):
    """Internal epoch engine. Caller holds lock and has explicitly authorized runtime.

    Dependencies are historical T04 primitives, injected for CPU regression tests.
    No CLI invokes this function in Stage 3B.
    """
    child=Path(child); cfg=c.load(child/'config.resolved.json'); policy=c.load(child/'continuation_policy.json')
    start=state['epoch']; next_budget=next((b for b in policy['milestones'] if b>start),None)
    c.require(target==next_budget and start<target,'Target must be next approved milestone')
    last=ck.journal(child,production=production)[0][-1]
    c.require(start==last['epoch'] and state['manifest_sha256']==last['manifest_sha256'] and state['config_sha256']==last['config_sha256'],'Stale or foreign resume state')
    model.load_state_dict(state['model_state_dict'],strict=True)
    # Validate mapping before optimizer.load_state_dict can silently zip parameters.
    saved=state['optimizer_state_dict']['param_groups']; live=optimizer.param_groups
    c.require(len(live)==len(saved) and all(a.get('name')==b.get('name') and len(a['params'])==len(b['params']) for a,b in zip(live,saved)),'Optimizer group mismatch')
    for a,b in zip(live,saved):
        for param,key in zip(a['params'],b['params']):
            slot=state['optimizer_state_dict']['state'][key]
            c.require(param.shape==slot['exp_avg'].shape==slot['exp_avg_sq'].shape,'Optimizer shape mismatch')
    optimizer.load_state_dict(state['optimizer_state_dict']); scheduler.load_state_dict(state['scheduler_state_dict']); restore_rng(state['rng_state'])
    best=state['best_metric']; best_epoch=state['best_epoch']; weights={'alpha_output':1.,'q0_output':1.}
    for epoch in range(start+1,target+1):
        seed_loader(train_loader,cfg['seed'],epoch); timer=telemetry_start(device)
        tr=run_epoch(train_loader,model,criterion,device,weights,optimizer,precision=cfg['precision'],accumulation=1,scaler=None)
        va=run_epoch(val_loader,model,criterion,device,weights,precision=cfg['precision'])
        c.require(all(math.isfinite(float(x)) for x in (tr['loss'],va['loss'],va['accuracy'])),'Nonfinite metric')
        if production:
            c.require(tr['samples']==11200 and va['samples']==1400 and tr['optimizer_steps']==tr['optimizer_steps_completed']==1400 and tr['optimizer_steps_skipped']==0 and va['optimizer_steps']==0,'Epoch sample/step mismatch')
        scheduler.step(va['loss']); score=float(va['accuracy'])
        if score>best: best=score; best_epoch=epoch
        row=record_fn(epoch,tr,va,optimizer)
        telemetry=telemetry_fn(timer,device,optimizer,tr,va,cfg['batch_size'],1)
        new=dict(state,epoch=epoch,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),rng_state=capture_rng(),best_metric=best,best_epoch=best_epoch,stagnant=epoch-best_epoch,metrics_row=row)
        ck.commit(child,new,telemetry,production=production)
    return ck.journal(child,production=production)[0][-1]


def historical_components(child):
    """Build historical runtime objects, never read test metadata. No training here."""
    validate_runtime_source(child)
    environment_check(child)
    from train_utils.t04_session_worker import build_strategy_model, FACTORIES
    from train_utils.ordinal_loss import build_moment_criterion
    cfg=c.load(Path(child)/'config.resolved.json')
    c.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'One CUDA device required')
    device=torch.device('cuda'); train,val=loaders(cfg,c.plan()['split_hashes'])
    model,opt=build_strategy_model(cfg,FACTORIES); model=model.to(device)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=4,min_lr=1e-8)
    criterion=build_moment_criterion(cfg['moment_loss'],device=device)
    return model,opt,scheduler,criterion,device,train,val


def execute_reviewed_segment(child,target):
    """Internal integration for Stage 3C; no CLI or scheduler invokes it here.

    Stage 3C must supply external authorization and environment preflight before
    calling. This function is deliberately not reachable from the Stage 3B CLI.
    """
    child=Path(child).resolve(); registry=ck.immutable_check(c.ROOT)
    c.require(any(c.inside(c.ROOT,r['path']).resolve()==child for r in registry),'Unregistered child')
    validate_runtime_source(child)
    environment_check(child)
    from train_utils.t04_resume_state import capture_rng,restore_rng,seed_loader_epoch
    from train_utils.t04_session_training import _record
    from train_utils.t04_precision import run_epoch
    from train_utils.t04_telemetry import cuda_reset,epoch_telemetry
    with ck.lock(child):
        c.require(ck.journal(child)[0][0]['telemetry']['runtime_source_hashes']==engine_hashes(),'Stage 3B runtime source changed')
        state=ck.load_latest(child)
        model,opt,sch,criterion,device,train,val=historical_components(child)
        return run_epochs(child,target,model,opt,sch,criterion,device,train,val,state=state,record_fn=_record,run_epoch=run_epoch,telemetry_start=cuda_reset,telemetry_fn=epoch_telemetry,seed_loader=seed_loader_epoch,capture_rng=capture_rng,restore_rng=restore_rng)


def main():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True); mode.add_argument('--preview',action='store_true'); mode.add_argument('--verify-bootstrap',action='store_true'); mode.add_argument('--bootstrap',action='store_true'); p.add_argument('--arm',choices=['exact','restart25']); p.add_argument('--seed',type=int,choices=[42,123,2026]); p.add_argument('--apply',action='store_true'); args=p.parse_args()
    registry=ck.immutable_check(c.ROOT)
    if args.bootstrap:
        c.require(args.apply and args.arm is not None and args.seed is not None,'Explicit single-child bootstrap required')
        c.require(not subprocess.check_output(['git','-C',str(c.REPO),'status','--porcelain'],text=True).strip(),'Commit Stage 3B and clean working tree before bootstrap')
        c.require(subprocess.check_output(['git','-C',str(c.REPO),'branch','--show-current'],text=True).strip()==c.BRANCH,'Wrong branch')
        c.require(subprocess.run(['git','-C',str(c.REPO),'merge-base','--is-ancestor','536ae53422fbcf1347873b10e492156cad3de54f','HEAD']).returncode==0,'Wrong implementation ancestry')
    else: c.require(not args.apply,'--apply only with --bootstrap')
    selected=[r for r in registry if (args.arm is None or r['arm']==args.arm) and (args.seed is None or r['seed']==args.seed)]
    result=[]
    for r in selected:
        child=c.inside(c.ROOT,r['path'])
        environment_check(child)
        validate_runtime_source(child)
        cfg=c.load(child/'config.resolved.json')
        for split in ('train','val'):
            c.require(c.sha(c.inside(Path(cfg['dataset_root'])/'splits',split+'.csv'))==c.plan()['split_hashes'][split],'Dataset split changed')
        if args.preview:
            s=parent_state(child); new=transition(s,r['arm'],r['manifest_sha256'],c.sha(child/'config.resolved.json'))
            result.append(dict(run_id=r['run_id'],epoch=80,lr=[g['lr'] for g in new['optimizer_state_dict']['param_groups']],scheduler_epoch=new['scheduler_state_dict']['last_epoch'],best_epoch=new['best_epoch']))
            del s,new
        elif args.bootstrap:
            with ck.lock(child): result.append(bootstrap_child(child))
        else:
            result.append(dict(run_id=r['run_id'],**verify_bootstrap(child)))
    print(json.dumps({'status':'PASS','execution_authorized':False,'runs':result},indent=2,allow_nan=False))

if __name__=='__main__': main()
