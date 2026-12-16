"""Verified GPU construction, preflight and segment execution for Stage 3C."""
import os
import json
from pathlib import Path
import sys
import uuid
import torch
from . import common as c, checkpoints as ck, continuation as co
from .bootstrap import equal_state
from . import stage3c as sc


def cpu_tree(value):
    if isinstance(value,torch.Tensor): return value.detach().cpu()
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return value


def verify_imports(child):
    """Ensure historical imports actually resolve to the verified checkout bytes."""
    source=c.load(Path(child)/'source_manifest.json')
    repo=c.REPO.resolve()
    for name,module in list(sys.modules.items()):
        if name.split('.')[0] not in ('data','models','train_utils','config'): continue
        filename=getattr(module,'__file__',None)
        if filename is None:
            # Namespace packages are permitted only from the historical checkout.
            paths=getattr(module,'__path__',None)
            c.require(paths is not None and set(map(lambda p:Path(p).resolve(),paths))=={repo/name.replace('.','/')},'Foreign namespace package: '+name)
            continue
        path=Path(filename).resolve()
        c.require(path.is_relative_to(repo),'Foreign historical module: '+name)
        rel=str(path.relative_to(repo))
        c.require(rel in source and c.sha(path)==source[rel],'Unverified historical import: '+name)


def build(child):
    co.validate_runtime_source(child); co.environment_check(child)
    from train_utils.t04_session_worker import build_strategy_model, FACTORIES
    from train_utils.t04_optimizers import build_t04_optimizer
    from train_utils.ordinal_loss import build_moment_criterion
    from train_utils.t04_training_termination import validate_protocol
    from .validation_loader import loaders
    cfg=c.load(Path(child)/'config.resolved.json'); policy=c.load(Path(child)/'continuation_policy.json')
    c.require(cfg['model']=='clip' and cfg['strategy']=='S4' and cfg['precision']=='bf16' and cfg['batch_size']==8 and cfg['gradient_accumulation']==1 and cfg['epochs']==200 and policy['effective_workers']==0 and policy['evaluation']==['val'],'Historical runtime configuration differs')
    validate_protocol(cfg['training_protocol'],cfg['training_protocol_hash'],cfg['epochs'])
    device=torch.device('cuda:0')
    train,val=loaders(cfg,c.plan()['split_hashes'])
    c.require(len(train.dataset)==11200 and len(val.dataset)==1400 and len(train)==1400 and len(val)==175 and train.num_workers==val.num_workers==0,'DataLoader inventory mismatch')
    model,initial=build_strategy_model(cfg,FACTORIES)
    del initial
    model=model.to(device)
    # Build optimizer after device migration; identical frozen group constructor.
    opt=build_t04_optimizer(model,cfg['learning_rates'],optimizer_type=cfg['optimizer']['type'],weight_decay=cfg['optimizer']['weight_decay'])
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=4,min_lr=1e-8)
    criterion=build_moment_criterion(cfg['moment_loss'],device=device)
    verify_imports(child)
    return model,opt,sch,criterion,device,train,val


def restore_and_verify(state,model,opt,sch,restore_rng,capture_rng):
    """Strictly check parameter inventory, group ordering, device and actual restored state."""
    saved=state['optimizer_state_dict']['param_groups']
    live=opt.param_groups
    c.require(len(live)==len(saved)==3,'Optimizer group count')
    expected=[p for p in model.parameters() if p.requires_grad]
    actual=[p for g in live for p in g['params']]
    c.require(len(actual)==len(expected)==205 and len({id(p) for p in actual})==205 and {id(p) for p in actual}=={id(p) for p in expected},'Optimizer mapping is not exactly the live trainable model')
    c.require(sum(p.numel() for p in expected)==85808664,'Unexpected parameter count')
    for a,b in zip(live,saved):
        c.require(a.get('name')==b.get('name') and len(a['params'])==len(b['params']),'Optimizer group mapping differs')
        for p,i in zip(a['params'],b['params']):
            slot=state['optimizer_state_dict']['state'][i]
            c.require(p.is_cuda and p.dtype==torch.float32 and p.shape==slot['exp_avg'].shape==slot['exp_avg_sq'].shape,'Optimizer parameter device/dtype/shape mismatch')
    model.load_state_dict(state['model_state_dict'],strict=True)
    opt.load_state_dict(state['optimizer_state_dict']); sch.load_state_dict(state['scheduler_state_dict'])
    for p in actual:
        slot=opt.state[p]
        c.require(slot['exp_avg'].device==p.device and slot['exp_avg_sq'].device==p.device,'Optimizer moment device mismatch')
    c.require(equal_state(cpu_tree(model.state_dict()),state['model_state_dict']),'Restored model mismatch')
    c.require(equal_state(cpu_tree(opt.state_dict()),state['optimizer_state_dict']),'Restored optimizer mismatch')
    c.require(equal_state(sch.state_dict(),state['scheduler_state_dict']),'Restored scheduler mismatch')
    restore_rng(state['rng_state'])
    c.require(equal_state(cpu_tree(capture_rng()),state['rng_state']),'Restored RNG mismatch')
    return {'model_tensors':len(state['model_state_dict']),'optimizer_slots':len(actual),'steps_per_slot':state['epoch']*1400,'scheduler_epoch':sch.last_epoch,'lr':[g['lr'] for g in opt.param_groups]}


def check_smoke_lineage(child,production_child,k):
    """The smoke bootstrap must equal production except for the smoke identity."""
    for name in ('config.resolved.json','parent_provenance.json','history_prefix.csv','moment_epoch_metrics.csv','source_manifest.json'):
        c.require(c.sha(child/name)==c.sha(production_child/name),'Smoke input differs: '+name)
    c.require(c.tree(child/'source')==c.tree(production_child/'source'),'Smoke source differs')
    policy=c.load(production_child/'continuation_policy.json'); policy['milestones']=[81,82] if k[1]==42 else [81]
    c.require(c.load(child/'continuation_policy.json')==policy,'Smoke policy differs')
    prod=ck.load_latest(production_child,readonly=True)
    c.require(prod['epoch']==80,'Smoke requires pristine production')
    smoke=torch.load(ck.runtime(child)/'epoch_000080/checkpoint.pth',map_location='cpu',weights_only=False)
    expected=dict(prod,manifest_sha256=c.sha(child/'run_manifest.json'),config_sha256=c.sha(child/'config.resolved.json'))
    c.require(equal_state(smoke,expected),'Smoke checkpoint differs from approved production bootstrap')


def worker(mode,k,target,authorization):
    c.require(mode in ('preflight','smoke','production') and k in sc.MATRIX,'Invalid worker request')
    ident=sc.code_identity()
    if mode=='production':
        sc.verify_authorization(authorization,ident)
        c.require(target in (120,160,200),'Invalid production target')
        child=sc.registered()[k]
    else:
        c.require(authorization is None,'Smoke cannot accept production authorization')
        c.require(not sc.auth_path().exists(),'Smoke is closed after production authorization')
        parent=sc.registered()[k]; original=sc.check_one_production(k,parent,pristine=True); child=sc.smoke_registry(ident,selected=k)[k]
        row=next(r for r in c.load(sc.campaign()/'campaign.json')['runs'] if sc.key(r)==k)
        c.require(row['production_commit_sha256']==original['commit_sha256'],'Production bootstrap transaction changed')
        c.require(mode=='preflight' or target in ([81,82] if k[1]==42 else [81]),'Invalid smoke target')
    co.validate_runtime_source(child); co.environment_check(child)
    from train_utils.t04_resume_state import capture_rng, restore_rng, seed_loader_epoch
    from train_utils.t04_session_training import _record
    from train_utils.t04_precision import run_epoch
    from train_utils.t04_telemetry import cuda_reset, epoch_telemetry
    with ck.lock(child), sc.resource_lock():
        if mode=='production':
            sc.verify_authorization(authorization,ident,selected=k)
            sc.check_one_production(k,child)
        records,_=ck.journal(child); start=records[-1]['epoch']
        if mode=='production':
            for row in records[1:]:
                t=row['telemetry']['stage3c']
                c.require(t['scope']=='production' and t['code']==ident and t['authorization_sha256']==authorization and t['production_bootstrap']==sc.PINS[k],'Foreign or unauthorized production history')
        if mode=='preflight': c.require(start==80,'Preflight requires epoch 80')
        elif mode=='smoke':
            pre=c.load(c.inside(child,'preflight.json'))
            c.require(pre['status']=='PASS' and pre['code']==ident and pre['production_bootstrap']==sc.PINS[k] and pre['smoke_manifest']==c.sha(child/'run_manifest.json'),'Missing or foreign preflight evidence')
            c.require(start in (target-1,target),'Smoke target must be consecutive')
        else:
            c.require(start==target or sc.next_target(start)==target,'Target must be next production milestone')
        if mode!='preflight' and start==target:
            return {'status':'ALREADY_COMMITTED','mode':mode,'arm':k[0],'seed':k[1],'epoch':start}
        seconds=600 if mode=='preflight' else 900 if mode=='smoke' else (target-start)*240+600
        runtime=sc.single_device(minimum_seconds=seconds)
        runtime.update(effective_workers=0,configured_workers=2,precision='bf16',batch_size=8,gradient_accumulation=1,torch_version=torch.__version__,cuda_version=torch.version.cuda,cudnn=torch.backends.cudnn.version())
        torch.set_num_threads(1)
        if mode=='preflight':
            check_smoke_lineage(child,parent,k)
            state=ck.load_latest(child,readonly=True)
        else:
            state=ck.load_latest(child)
        model,opt,sch,criterion,device,train,val=build(child)
        restored=restore_and_verify(state,model,opt,sch,restore_rng,capture_rng)
        verify_imports(child)
        if mode=='preflight':
            receipt={'status':'PASS','epoch':80,'code':ident,'production_bootstrap':sc.PINS[k],'smoke_manifest':c.sha(child/'run_manifest.json'),'restored':restored,'runtime':runtime,'train_samples':len(train.dataset),'val_samples':len(val.dataset),'training_performed':False}
            sc.atomic_json(child/'preflight.json',receipt)
            return receipt
        invocation=uuid.uuid4().hex
        epoch_number=start
        def record(epoch,tr,va,optimizer):
            nonlocal epoch_number
            epoch_number=epoch
            return _record(epoch,tr,va,optimizer)
        def telemetry(timer,dev,optimizer,tr,va,batch,accumulation):
            result=epoch_telemetry(timer,dev,optimizer,tr,va,batch,accumulation)
            print('EPOCH RESULT (before journal commit)',epoch_number,'val_joint',va['accuracy'],json.dumps(result,sort_keys=True,allow_nan=False),flush=True)
            result['stage3c']={'scope':'production' if mode=='production' else 'smoke','code':ident,'production_bootstrap':sc.PINS[k],'authorization_sha256':authorization,'invocation':invocation,'start_epoch':start,'target':target,'runtime':runtime,'train_samples':tr['samples'],'val_samples':va['samples'],'optimizer_steps':tr['optimizer_steps_completed']}
            return result
        # Stage 3B run_epochs is intentionally reused unmodified. Smoke budgets
        # are defined only in the isolated smoke policy, but real state checks stay on.
        result=co.run_epochs(child,target,model,opt,sch,criterion,device,train,val,state=state,record_fn=record,run_epoch=run_epoch,telemetry_start=cuda_reset,telemetry_fn=telemetry,seed_loader=seed_loader_epoch,capture_rng=capture_rng,restore_rng=restore_rng,production=True)
        return {'status':'PASS','mode':mode,'arm':k[0],'seed':k[1],'epoch':result['epoch'],'checkpoint_sha256':result['checkpoint_sha256'],'best':result['best'],'extension_best':result['extension_best']}
