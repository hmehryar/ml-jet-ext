"""Read-only T05-02 validation evaluator. No training or test loader calls."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import uuid
import tempfile
import shutil

TRAIN = '5ac9c925602a6b43c05f5b6ee98b820ec913c83a'
FREEZE = '1d3146064dbcb6bbdb3b5f5ff46d5fb61d7feb3e58541ff716136aa827472aca'
SEEDS = (42,123,2026)
ARMS = ('exact','restart25')
BUDGETS = (120,160,200)
FILES = {'tools/t05_02/evaluation_v1.py','tests/test_t05_02_evaluation_v1.py','docs/T05-02-STAGE6-EVALUATION.md'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def matrix(freeze):
    """60 logical references, preserving selection at each budget."""
    runs = {(r['arm'],r['seed']):r for r in freeze['production_runs']}
    require(len(freeze['production_runs'])==len(runs)==6 and set(runs)=={(a,s) for a in ARMS for s in SEEDS},'Run matrix mismatch')
    refs=[]
    def add(arm,seed,budget,kind,epoch,path,digest,score,child,owner):
        refs.append(dict(arm=arm,seed=seed,budget=budget,kind=kind,epoch=epoch,path=str(path),checkpoint_sha256=digest,expected_accuracy=float(score),child=str(child),owner=owner))
    for seed in SEEDS:
        parent=freeze['baseline']['parents'][str(seed)]; pin=parent['pins']; run=runs['exact',seed]; child=Path(run['child'])
        add('historical',seed,80,'cumulative_best',pin['best_epoch'],parent['best'],pin['best_sha256'],parent['best_metric'],child,'parent')
        add('historical',seed,80,'terminal',80,parent['terminal'],pin['terminal_sha256'],run['milestones']['80']['row']['val_joint_accuracy'],child,'parent')
    for arm in ARMS:
        for seed in SEEDS:
            run=runs[arm,seed]; child=Path(run['child']); base=child/'runtime-v1'; parent=freeze['baseline']['parents'][str(seed)]
            for budget in BUDGETS:
                r=run['milestones'][str(budget)]
                require(r['epoch']==budget,'Milestone identity')
                add(arm,seed,budget,'terminal',budget,base/f'epoch_{budget:06d}/checkpoint.pth',r['checkpoint_sha256'],r['row']['val_joint_accuracy'],child,'child')
                for kind,key in [('cumulative_best','best'),('extension_best','extension_best')]:
                    v=r[key]; e=v['epoch']; owner=v['kind']
                    require(1<=e<=budget and (kind!='extension_best' or (owner=='child' and e>80)),'Selection budget mismatch')
                    if owner=='parent':
                        require(v['path']==parent['best'] and v['sha256']==parent['pins']['best_sha256'] and e==parent['pins']['best_epoch'],'Foreign historical selection')
                        path=Path(parent['best'])
                    else:
                        require(owner=='child' and e in run['protected_epochs'] and v['path']==f'epoch_{e:06d}/checkpoint.pth','Foreign child selection')
                        path=base/v['path']
                    add(arm,seed,budget,kind,e,path,v['sha256'],v['metric'],child,owner)
    require(len(refs)==60 and len({(r['arm'],r['seed'],r['budget'],r['kind']) for r in refs})==60,'Logical coverage')
    unique={}
    for r in refs:
        key=r['checkpoint_sha256']
        if key in unique:
            old=unique[key]
            require(all(r[k]==old[k] for k in ('seed','epoch','path','owner','expected_accuracy')),'Conflicting checkpoint aliases')
        else: unique[key]=r
    require(len(unique)==31,'Distinct checkpoint coverage')
    return refs,list(unique.values())


def code_identity():
    from . import common as c
    def git(*a): return subprocess.check_output(['git','-C',str(c.REPO),*a],text=True).strip()
    require(git('branch','--show-current')==c.BRANCH and not git('status','--porcelain'),'Commit additive patch; require clean branch')
    require(subprocess.run(['git','-C',str(c.REPO),'merge-base','--is-ancestor',TRAIN,'HEAD']).returncode==0,'Wrong training ancestry')
    changes=git('diff','--name-status',TRAIN,'HEAD').splitlines()
    require(set(changes)=={'A\t'+p for p in FILES},'Only accepted additive evaluation files allowed')
    return dict(commit=git('rev-parse','HEAD'),files={p:c.sha(c.REPO/p) for p in sorted(FILES)})


def context():
    from . import common as c, stage3c as sc
    root=Path(str(c.ROOT)+'_evaluation_v1')
    require(root.is_dir() and not root.is_symlink(),'Missing or unsafe evaluation root')
    f=c.inside(root,'training_freeze.json')
    require(c.sha(f)==FREEZE,'Freeze receipt changed')
    freeze=c.load(f); ident=code_identity(); t=freeze['training_identity']
    require(freeze['status']=='PASS' and freeze['evaluation_scope']=='validation_only' and freeze['test_evaluated'] is False and t['commit']==TRAIN,'Freeze identity')
    for p,d in t['files'].items(): require(c.sha(c.REPO/p)==d,'Training code changed: '+p)
    for p,d in t['engine'].items(): require(c.sha(c.REPO/'tools/t05_02'/p)==d,'Training engine changed: '+p)
    require(c.sha(c.PLAN)==freeze['approved_plan_sha256'],'Plan changed')
    require(c.sha(c.REPO/'tools/t05_01/metrics.py')==freeze['metric_source_sha256'],'Metric source changed')
    require(c.sha(c.REPO/'results/t05_01/phase3a/provenance/metric_definitions.json')==freeze['metric_definitions_sha256'],'Metric definitions changed')
    sc.verify_authorization(freeze['authorization_sha256'],t)
    return root,freeze,ident


def live_audit(freeze):
    from . import common as c, checkpoints as ck, stage3c as sc
    from .audit_baseline import audit
    require(audit()==freeze['baseline'],'Historical baseline drift')
    registry=sc.registered()
    for r in freeze['production_runs']:
        key=r['arm'],r['seed']; child=registry[key]; base=ck.runtime(child)
        require(str(child)==r['child'] and c.sha(child/'run_manifest.json')==r['manifest_sha256'],'Child drift')
        records,protected=ck.journal(child,verify_bytes=True)
        require(len(records)==121 and sorted(protected)==r['protected_epochs'] and not list(base.glob('.pending-*')),'Journal coverage')
        require(c.sha(base/'epoch_000200/commit.json')==r['journal_tip_sha256'] and c.sha(base/'moment_epoch_metrics.csv')==r['history_sha256'],'Journal/history drift')
        require(all(records[e-80]==r['milestones'][str(e)] for e in (80,*BUDGETS)),'Milestone drift')


def manifest(root,freeze,ident):
    from . import common as c, stage3c as sc
    live_audit(freeze); refs,unique=matrix(freeze)
    for r in unique: require(c.sha(Path(r['path']))==r['checkpoint_sha256'],'Checkpoint changed')
    data_info=dataset_info()
    m=dict(validation_data_sha256=data_digest(data_info),schema='t05_02_validation_v1',freeze_sha256=FREEZE,evaluation_identity=ident,split='val',split_sha256=c.plan()['split_hashes']['val'],precision='bf16',batch_size=8,workers=0,moments=[1,2,3],class_values={'alpha':[.2,.25,.3,.35,.4,.45,.5],'q0':[1.,1.5,2.,2.5,3.]},references=refs,checkpoints=unique)
    path=root/'evaluation_manifest.json'
    if path.exists(): require(c.load(path)==m,'Existing manifest differs')
    else: sc.atomic_json(path,m)
    return {'status':'PASS','references':len(refs),'checkpoints':len(unique),'manifest_sha256':c.sha(path),'path':str(path)}


def read_manifest(root,freeze,ident,digest):
    from . import common as c
    path=c.inside(root,'evaluation_manifest.json'); require(c.sha(path)==digest,'Manifest SHA mismatch')
    m=c.load(path); refs,unique=matrix(freeze)
    require(m['schema']=='t05_02_validation_v1' and m['class_values']=={'alpha':[.2,.25,.3,.35,.4,.45,.5],'q0':[1.,1.5,2.,2.5,3.]} and m['evaluation_identity']==ident and m['freeze_sha256']==FREEZE and m['references']==refs and m['checkpoints']==unique and m['split']=='val' and m['split_sha256']==c.plan()['split_hashes']['val'] and m['precision']=='bf16' and m['batch_size']==8 and m['workers']==0 and m['moments']==[1,2,3],'Manifest identity mismatch')
    return m


def validate_predictions(data,ids,ya,yq):
    import numpy as np
    from tools.t05_01.metrics import joint
    require(set(data)=={'sample_ids','true_alpha','true_q0','alpha_logits','q0_logits'},'Prediction keys')
    require(len(ids)==1400 and len(set(ids))==1400,'Validation ID count')
    require(np.array_equal(data['sample_ids'],ids) and np.array_equal(data['true_alpha'],ya) and np.array_equal(data['true_q0'],yq),'Validation alignment')
    require(np.array_equal(np.bincount(np.asarray(ya)*5+np.asarray(yq),minlength=35),[40]*35),'Validation balance')
    return joint(data['true_alpha'],data['true_q0'],data['alpha_logits'],data['q0_logits'])


def dataset_info():
    import numpy as np
    from . import common as c
    from tools.t05_01.metrics import ALPHA,Q0
    root=Path(c.plan()['parents']['42']['config']['dataset_root']); path=c.inside(root/'splits','val.csv')
    require(c.sha(path)==c.plan()['split_hashes']['val'],'Validation split drift')
    with path.open(newline='') as f: rows=list(csv.DictReader(f))
    ids=[r['agg_file_path'] for r in rows]
    for sid in ids: require(c.inside(root,sid).is_file(),'Missing validation aggregate')
    def labels(key,values):
        out=[]
        for r in rows:
            matches=np.flatnonzero(np.isclose(float(r[key]),values,atol=1e-12,rtol=0)); require(len(matches)==1,'Invalid physical class');out.append(int(matches[0]))
        return np.asarray(out,dtype=np.int64)
    require(len(ids)==1400 and len(set(ids))==1400,'Validation sample inventory')
    ya,yq=labels('alpha',ALPHA),labels('q0',Q0)
    require(np.array_equal(np.bincount(ya*5+yq,minlength=35),[40]*35),'Validation balance')
    return root,path,ids,ya,yq


def data_digest(info):
    # This pins current validation image bytes for this campaign, not historical image bytes.
    from . import common as c
    root,path,ids,_,_=info
    h=hashlib.sha256()
    h.update((c.sha(path)+'\n').encode())
    for sid in ids:
        h.update((json.dumps([sid,c.sha(c.inside(root,sid))],ensure_ascii=True,separators=(',',':'))+'\n').encode())
    return h.hexdigest()


def checked_data(m):
    info=dataset_info(); require(data_digest(info)==m['validation_data_sha256'],'Validation image/split bytes changed')
    return info


def regression(metrics,r,freeze):
    require(abs(metrics['joint_accuracy']-r['expected_accuracy'])<1e-12,'Recorded joint accuracy regression: '+str((r['expected_accuracy'],metrics['joint_accuracy'])))
    if r['arm']=='historical' and r['kind']=='cumulative_best':
        old=freeze['baseline']['parents'][str(r['seed'])]['standardized_baseline']
        fields=set(metrics)&set(old)
        require('joint_accuracy' in fields and 'joint_macro_f1' in fields,'Missing T05-01 regression fields')
        # Classification and physical error metrics must reproduce; NLL may differ with batch/kernel rounding.
        differences={k:abs(metrics[k]-float(old[k])) for k in fields}
        require(all(v<=1e-10 for k,v in differences.items() if k not in ('alpha_ce','q0_ce','joint_nll')),'T05-01 classification/physical regression: '+str(differences))
        require(all(v<=1e-5 for k,v in differences.items() if k in ('alpha_ce','q0_ce','joint_nll')),'T05-01 CE/NLL regression: '+str(differences))
        return differences
    return {}


def infer(r,freeze,device,info):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from . import common as c, continuation as co
    from .gpu_runtime import verify_imports
    from data.moment_loader import MomentJetDataset
    from train_utils.t04_session_worker import build_strategy_model, FACTORIES
    from train_utils.t04_precision import autocast_context
    child=Path(r['child']); co.validate_runtime_source(child); co.environment_check(child)
    cfg=c.load(child/'config.resolved.json'); require(cfg['model']=='clip' and cfg['strategy']=='S4' and cfg['moments']==[1,2,3] and cfg['precision']=='bf16' and cfg['batch_size']==8 and cfg['fold'] is None,'Inference config mismatch')
    root,path,ids,ya,yq=info
    require(Path(cfg['dataset_root']).resolve()==root.resolve(),'Dataset root mismatch')
    ds=MomentJetDataset(path,root,[1,2,3],True,True)
    require(list(ds.df['agg_file_path'])==ids and np.array_equal(ds.alpha_labels,ya) and np.array_equal(ds.q0_labels,yq),'Dataset order mismatch')
    loader=DataLoader(ds,batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
    p=Path(r['path']); require(c.sha(p)==r['checkpoint_sha256'],'Checkpoint drift before load')
    # Only deserialize locally produced, SHA-pinned trusted research checkpoints.
    state=torch.load(p,map_location='cpu',weights_only=False)
    pin=freeze['baseline']['parents'][str(r['seed'])]['pins']
    mh,ch=(pin['manifest_sha256'],pin['config_sha256']) if r['owner']=='parent' else (c.sha(child/'run_manifest.json'),c.sha(child/'config.resolved.json'))
    require(state['resume_schema']==1 and state['epoch']==r['epoch'] and state['manifest_sha256']==mh and state['config_sha256']==ch,'Checkpoint schema/identity mismatch')
    weights=state['model_state_dict']; require(len(weights)==205 and sum(x.numel() for x in weights.values())==85808664 and all(x.dtype==torch.float32 and torch.isfinite(x).all().item() for x in weights.values()),'Model tensor inventory')
    model,optimizer=build_strategy_model(cfg,FACTORIES); del optimizer
    model.load_state_dict(weights,strict=True); del weights,state
    model=model.to(device).eval(); verify_imports(child)
    a=[];q=[];ta=[];tq=[]
    with torch.no_grad():
        for images,labels in loader:
            with autocast_context(device,'bf16'): out=model(images.to(device,non_blocking=True))
            a.append(out['alpha_output'].float().cpu().numpy());q.append(out['q0_output'].float().cpu().numpy())
            ta.extend(labels['alpha_output'].tolist());tq.extend(labels['q0_output'].tolist())
    data=dict(sample_ids=np.asarray(ids),true_alpha=np.asarray(ta,dtype=np.int64),true_q0=np.asarray(tq,dtype=np.int64),alpha_logits=np.concatenate(a),q0_logits=np.concatenate(q))
    validate_predictions(data,ids,ya,yq)
    require(c.sha(p)==r['checkpoint_sha256'],'Checkpoint drift after load')
    return data


def cache_read(path,r,freeze,digest,ids,ya,yq):
    import numpy as np
    from . import common as c
    require(path.is_dir() and not path.is_symlink(),'Unsafe cache directory')
    meta=c.load(c.inside(path,'receipt.json')); require(meta['training_performed'] is False and meta['test_evaluated'] is False and meta['checkpoint_sha256']==r['checkpoint_sha256'] and meta['manifest_sha256']==digest and meta['split']=='val' and meta['status']=='PASS','Cache identity mismatch')
    require(c.sha(c.inside(path,'predictions.npz'))==meta['predictions_sha256'],'Cache bytes changed')
    with np.load(path/'predictions.npz',allow_pickle=False) as z: data={k:z[k] for k in z.files}
    metrics,classes,cms,pa,pq=validate_predictions(data,ids,ya,yq)
    require(metrics==meta['metrics'],'Cache metric mismatch'); require(regression(metrics,r,freeze)==meta['regression_differences'],'Cache regression mismatch')
    return metrics,classes,cms,pa,pq


def worker(root,freeze,m,digest,indices):
    import numpy as np
    import torch
    from . import common as c, stage3c as sc
    import fcntl
    torch.set_num_threads(1)
    info=checked_data(m); _,_,ids,ya,yq=info; cache=c.inside(root,'cache');cache.mkdir(exist_ok=True)
    if indices!=[0]:
        first=m['checkpoints'][0]; cache_read(c.inside(cache,first['checkpoint_sha256']),first,freeze,digest,ids,ya,yq)
    with sc.resource_lock():
        runtime=sc.single_device(minimum_seconds=600)
        for i in indices:
            require(0<=i<len(m['checkpoints']),'Invalid task index'); r=m['checkpoints'][i]; key=r['checkpoint_sha256']; dest=c.inside(cache,key)
            with (cache/(key+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if dest.exists(): cache_read(dest,r,freeze,digest,ids,ya,yq); print('CACHE PASS',i,key,flush=True);continue
                data=infer(r,freeze,torch.device('cuda:0'),info)
                metrics,*_=validate_predictions(data,ids,ya,yq); differences=regression(metrics,r,freeze)
                stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=cache))
                try:
                    np.savez_compressed(stage/'predictions.npz',**data)
                    c.dump(stage/'receipt.json',dict(status='PASS',split='val',checkpoint_sha256=key,manifest_sha256=digest,predictions_sha256=c.sha(stage/'predictions.npz'),metrics=metrics,regression_differences=differences,runtime=runtime,training_performed=False,test_evaluated=False))
                    cache_read(stage,r,freeze,digest,ids,ya,yq);require(not dest.exists(),'Cache collision');stage.rename(dest)
                finally:
                    if stage.exists(): shutil.rmtree(stage)
                print('INFERENCE PASS',i,key,metrics['joint_accuracy'],flush=True)
                torch.cuda.empty_cache()
    require(data_digest(info)==m['validation_data_sha256'],'Validation bytes changed during inference')
    return {'status':'PASS','indices':indices}



def status(root,freeze,m,digest,*,full_audit=False):
    from . import common as c, stage3c as sc
    _,_,ids,ya,yq=checked_data(m); done=[]; missing=[]; receipts=[]
    cache=c.inside(root,'cache')
    for i,r in enumerate(m['checkpoints']):
        path=c.inside(cache,r['checkpoint_sha256'])
        if path.exists():
            cache_read(path,r,freeze,digest,ids,ya,yq);done.append(i)
            receipts.append(dict(index=i,checkpoint_sha256=r['checkpoint_sha256'],receipt_sha256=c.sha(path/'receipt.json'),predictions_sha256=c.sha(path/'predictions.npz')))
        else:missing.append(i)
    pending=sorted(p.name for p in cache.glob('.pending-*'))
    out=dict(status='PASS' if not missing and not pending else 'INCOMPLETE',verified=done,missing=missing,pending=pending,training_performed=False,test_evaluated=False)
    if full_audit:
        require(out['status']=='PASS','Inference is incomplete or has orphan staging')
        live_audit(freeze)
        for r in m['checkpoints']: require(c.sha(Path(r['path']))==r['checkpoint_sha256'],'Checkpoint changed')
        record=dict(schema='t05_02_inference_audit_v1',manifest_sha256=digest,freeze_sha256=FREEZE,validation_data_sha256=m['validation_data_sha256'],receipts=receipts,**out)
        path=root/'inference_audit.json'
        if path.exists():require(c.load(path)==record,'Existing inference audit differs')
        else:sc.atomic_json(path,record)
        out['audit_sha256']=c.sha(path)
    return out


def launch(root,freeze,m,digest,parallel,execute):
    from . import common as c, stage3c as sc
    require(1<=parallel<=4,'Parallelism must be 1–4')
    progress=status(root,freeze,m,digest)
    require(0 in progress['verified'] and not progress['pending'],'Accept first historical smoke; inspect orphan staging')
    remaining=progress['missing']
    if not remaining:return dict(status='ALREADY_COMPLETE',assignments=[])
    a=sc.allocation(minimum_seconds=600); cpus=sorted(os.sched_getaffinity(0)); devices=a['migs']
    n=min(parallel,len(cpus),len(devices),len(remaining))
    require(n==min(parallel,len(remaining)),'Insufficient assigned MIGs/CPU cores')
    assignments=[dict(mig=devices[i],cpu=cpus[i],indices=remaining[i::n]) for i in range(n)]
    if not execute:return dict(status='PREVIEW_ONLY',assignments=assignments)
    logs=c.inside(root,'logs');logs.mkdir(exist_ok=True); logs=logs/uuid.uuid4().hex;logs.mkdir()
    jobs=[]; results=[]
    try:
        for i,r in enumerate(assignments):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=r['mig'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            cmd=['taskset','-c',str(r['cpu']),sys.executable,'-m','tools.t05_02.evaluation_v1','worker','--manifest-sha',digest,'--indices',*map(str,r['indices']),'--execute']
            with (logs/f'worker-{i}.log').open('x') as stream:
                proc=subprocess.Popen(cmd,cwd=str(c.REPO),env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append(proc)
        for i,proc in enumerate(jobs):results.append(dict(worker=i,returncode=proc.wait()))
    finally:
        for proc in jobs:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for proc in jobs:
            if proc.poll() is None:proc.wait()
    out=dict(status='PASS' if all(r['returncode']==0 for r in results) else 'FAILED',assignments=assignments,results=results,logs=str(logs))
    c.dump(logs/'outcome.json',out)
    require(out['status']=='PASS','Worker failure; inspect '+str(logs))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['manifest','worker','status','launch','audit']);p.add_argument('--manifest-sha');p.add_argument('--indices',nargs='+',type=int);p.add_argument('--parallel',type=int,default=4);p.add_argument('--execute',action='store_true');a=p.parse_args()
    root,f,ident=context()
    if a.mode=='manifest':out=manifest(root,f,ident)
    else:
        require(a.manifest_sha is not None,'Explicit manifest SHA required');m=read_manifest(root,f,ident,a.manifest_sha)
        if a.mode=='worker':
            require(a.execute and a.indices and len(set(a.indices))==len(a.indices) and all(0<=i<len(m['checkpoints']) for i in a.indices),'Explicit worker indices and --execute required');out=worker(root,f,m,a.manifest_sha,a.indices)
        elif a.mode=='launch':out=launch(root,f,m,a.manifest_sha,a.parallel,a.execute)
        else:out=status(root,f,m,a.manifest_sha,full_audit=a.mode=='audit')
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':main()
