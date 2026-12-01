"""Stage 3C GPU execution and isolation. No automatic submission or authorization."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

from . import common as c, checkpoints as ck, continuation as co

BASE = '22506e8d4508ecb2402776dd34f3a7b0c22ec105'
ENGINE = {
    'bootstrap.py':'0fe9f0af51e4ae597d32768b06a91f8b367500b4f1daa4e840b54ffc3c10ea62',
    'checkpoints.py':'bfe877a83ab657797b9e7d7eb902f186de19c76e93427e17b5797727732ef7b9',
    'continuation.py':'d86da04f2a44a968c3a2d3a940f3effdc6552fdcd47cd1af262660235ff67348',
    'validation_loader.py':'e641a10527b5da8a136d7972726e389730e7c31c4332d7a16cbdfd641f3c622e',
}
PINS = {
    ('exact',42):'1a14299fb07f26007e45dde3f0fb9df46744ac5c88c43eee76312e30da2a40ed',
    ('exact',123):'d7d3f0c08ddba40e4bddc6c8e3e5a12edadb9d42199a39dd0f3aa7d6f1aacdfa',
    ('exact',2026):'5f6221d39c891981ce5de74e6bce33915eb120a8218be80a4ab29c61bcfdedd6',
    ('restart25',42):'76eb9f02a8411a010f77a6301449e08bbd28cf81ca8316891fa5b81951071872',
    ('restart25',123):'e1f7ff7c7daae86acf44f9f00926d2ccecec7b967761469b092357f608f2a016',
    ('restart25',2026):'a77bbde3576bd01e8e35d52819ebe9dba073b366b41c93ffcda2aa69bbc3a24d',
}
MATRIX = tuple(PINS)
APPROVAL = 'AUTHORIZE T05-02 PRODUCTION 80-200 VALIDATION ONLY'
PROFILE = 'nvidia_a100_80gb_pcie_1g.10gb'
MIG = re.compile(r'MIG-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\Z')


def git(*args):
    return subprocess.check_output(['git','-C',str(c.REPO),*args],text=True).strip()


def code_identity():
    c.require(co.engine_hashes()==ENGINE, 'Pinned Stage 3B engine changed')
    c.require(git('branch','--show-current')==c.BRANCH, 'Wrong feature branch')
    c.require(not git('status','--porcelain'), 'Commit and clean the checkout before execution')
    c.require(subprocess.run(['git','-C',str(c.REPO),'merge-base','--is-ancestor',BASE,'HEAD']).returncode==0,'Wrong Stage 3B ancestry')
    changed=set(git('diff','--name-only',BASE,'HEAD').splitlines())
    allowed={'tools/t05_02/stage3c.py','tools/t05_02/gpu_runtime.py','tools/t05_02/orchestrate.py','tests/test_t05_02_stage3c.py','docs/T05-02-STAGE3C-ORCHESTRATION.md','slurm/t05_02_stage3c.slurm'}
    c.require(changed==allowed,'Unexpected changes relative to accepted Stage 3B')
    for name in ('common.py','prepare.py','audit_baseline.py','__init__.py'):
        rel='tools/t05_02/'+name
        expected=subprocess.check_output(['git','-C',str(c.REPO),'show',BASE+':'+rel])
        c.require(hashlib.sha256(expected).hexdigest()==c.sha(c.REPO/rel),'Stage 3A code changed')
    return {'commit':git('rev-parse','HEAD'),'files':{p:c.sha(c.REPO/p) for p in sorted(allowed)},'engine':ENGINE}


def campaign(): return c.inside(c.ROOT,'_smoke/stage3c-v1')


def auth_path(): return c.inside(c.ROOT,'_protocols/stage3c-production-v1.json')


def key(row): return row['arm'],row['seed']


def registered():
    rows=ck.immutable_check(c.ROOT)
    c.require(tuple(map(key,rows))==MATRIX,'Production registry mismatch')
    return {key(r):c.inside(c.ROOT,r['path']) for r in rows}


def check_one_production(k,child,pristine=False):
    """Caller must hold child lock if this trajectory may be actively training."""
    path=c.inside(ck.runtime(child),'epoch_000080/checkpoint.pth')
    records,_=ck.journal(child)
    r=records[0]
    # journal verifies retained bytes, including epoch 80; additionally pin its identity.
    c.require(r['checkpoint_sha256']==PINS[k] and r['telemetry']['implementation_commit']==BASE and r['telemetry']['runtime_source_hashes']==ENGINE and r['telemetry']['training_performed'] is False,'Production bootstrap lineage mismatch')
    if pristine:
        base=ck.runtime(child)
        files=set()
        for f in base.rglob('*'):
            c.require(not f.is_symlink(),'Unexpected symlink in production runtime')
            if f.is_file(): files.add(str(f.relative_to(base)))
        c.require(files=={'epoch_000080/checkpoint.pth','epoch_000080/commit.json','moment_epoch_metrics.csv'},'Unexpected production runtime file inventory')
        c.require(len(records)==1,'Production advanced before smoke acceptance')
        c.require(not list(ck.runtime(child).glob('.pending-*')),'Unexpected production staging')
        cols,rows=ck.read_prefix(child)
        with (ck.runtime(child)/'moment_epoch_metrics.csv').open(newline='') as f:
            reader=csv.DictReader(f)
            c.require(reader.fieldnames==cols and list(reader)==rows,'Production history changed')
    return {'child':child,'latest':records[-1]['epoch'],'bootstrap':PINS[k],'commit_sha256':c.sha(path.parent/'commit.json')}


def check_production(pristine=False):
    """Read-only all-run audit, intended for a quiescent production registry."""
    return {k:check_one_production(k,child,pristine) for k,child in registered().items()}


@contextmanager
def campaign_lock():
    path=c.ROOT.parent/'.t05_02_stage3c_campaign.lock'
    fd=os.open(str(path),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def atomic_json(path,value):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix='.receipt-',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(value,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
        # link publishes without overwriting an existing receipt
        os.link(tmp,path); ck.sync_dir(path.parent)
    finally:
        os.unlink(tmp)


def smoke_relative(arm,seed): return Path(arm)/f'seed-{seed}'/f't05-02-smoke-{arm}-seed{seed}-v1'


def copy_bytes(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    c.require(not dst.exists(),'Destination exists')
    shutil.copyfile(src,dst)
    c.require(c.sha(src)==c.sha(dst),'Copy digest mismatch')


def make_smoke_child(parent,child,k,*,production=True):
    """Copy evidence bytes; rebind only the smoke identity and smoke epoch budget."""
    child.mkdir(parents=True)
    for name in ('config.resolved.json','parent_provenance.json','history_prefix.csv','moment_epoch_metrics.csv','source_manifest.json'):
        copy_bytes(parent/name,child/name)
    for rel in c.load(parent/'source_manifest.json'):
        copy_bytes(c.inside(parent/'source',rel),c.inside(child/'source',rel))
    c.require(c.tree(child/'source')==c.load(child/'source_manifest.json'),'Smoke snapshot mismatch')
    policy=c.load(parent/'continuation_policy.json')
    policy['milestones']=[81,82] if k[1]==42 else [81]
    c.dump(child/'continuation_policy.json',policy)
    manifest=c.load(parent/'run_manifest.json')
    manifest.update(run_id=child.name,stage='3C-smoke',state='SMOKE_ONLY',production_manifest_sha256=c.sha(parent/'run_manifest.json'),production_bootstrap_sha256=c.sha(ck.runtime(parent)/'epoch_000080/checkpoint.pth'),continuation_policy_sha256=c.sha(child/'continuation_policy.json'))
    c.dump(child/'run_manifest.json',manifest)
    (child/'sessions').mkdir(); ck.runtime(child).mkdir()
    state=ck.load_latest(parent,production=production,readonly=True)
    c.require(state['epoch']==80,'Smoke requires original bootstrap')
    state=dict(state,manifest_sha256=c.sha(child/'run_manifest.json'),config_sha256=c.sha(child/'config.resolved.json'))
    record=ck.commit(child,state,{'kind':'smoke-bootstrap','training_performed':False,'production_bootstrap_sha256':manifest['production_bootstrap_sha256'],'runtime_source_hashes':co.engine_hashes()},production=production)
    for p in (child/'source').rglob('*'):
        if p.is_file(): p.chmod(0o444)
    for p in sorted((child/'source').rglob('*'),key=lambda x:len(x.parts),reverse=True):
        if p.is_dir(): p.chmod(0o555)
    (child/'source').chmod(0o555)
    return record


def prepare_smoke():
    ident=code_identity()
    with campaign_lock():
        c.require(not auth_path().exists(),'Production already authorized')
        production=check_production(pristine=True)
        dest=campaign(); c.require(not dest.exists() and not dest.is_symlink(),'Smoke campaign exists; verify or investigate, never overwrite')
        dest.parent.mkdir(exist_ok=True); c.require(not dest.parent.is_symlink(),'Unsafe smoke parent')
        stage=Path(tempfile.mkdtemp(prefix='.stage3c-pending-',dir=dest.parent))
        try:
            rows=[]
            for k in MATRIX:
                rel=smoke_relative(*k); child=stage/rel
                record=make_smoke_child(production[k]['child'],child,k)
                files={n:h for n,h in c.tree(child).items() if not n.startswith('runtime-v1/')}
                rows.append({'arm':k[0],'seed':k[1],'path':str(rel),'files':files,'bootstrap':record['checkpoint_sha256'],'bootstrap_commit_sha256':c.sha(ck.runtime(child)/'epoch_000080/commit.json'),'production_bootstrap':PINS[k],'production_commit_sha256':production[k]['commit_sha256']})
            ck.write_json(stage/'campaign.json',{'schema':1,'code':ident,'runs':rows,'production_authorized':False})
            c.require(code_identity()==ident,'Code changed during preparation')
            check_production(pristine=True)
            ck.sync_dir(stage); os.rename(stage,dest); ck.sync_dir(dest.parent)
        except BaseException:
            print('Unpublished smoke staging retained:',stage,file=sys.stderr); raise
    return {'status':'PASS','smoke_children':6,'production_authorized':False,'campaign':str(dest)}


def smoke_registry(ident=None,selected=None):
    root=campaign(); c.require(root.is_dir() and not root.is_symlink(),'Prepare smoke campaign first')
    plan=c.load(c.inside(root,'campaign.json'))
    c.require(plan['schema']==1 and plan['production_authorized'] is False and plan['code']==(ident if ident is not None else code_identity()),'Smoke campaign/code identity mismatch')
    c.require(tuple(map(key,plan['runs']))==MATRIX,'Smoke matrix mismatch')
    result={}
    for row in plan['runs']:
        k=key(row); c.require(row['path']==str(smoke_relative(*k)) and row['production_bootstrap']==PINS[k],'Smoke path/lineage mismatch')
        child=c.inside(root,row['path'])
        if selected is not None and k!=selected: continue
        for rel,digest in row['files'].items(): c.require(c.sha(c.inside(child,rel))==digest,'Smoke evidence changed: '+rel)
        manifest=c.load(child/'run_manifest.json'); policy=c.load(child/'continuation_policy.json')
        c.require(manifest['stage']=='3C-smoke' and manifest['state']=='SMOKE_ONLY' and manifest['run_id']==child.name and manifest['execution_authorized'] is False and manifest['production_bootstrap_sha256']==PINS[k] and manifest['production_manifest_sha256']==ck.PREPARED_MANIFESTS[k],'Smoke manifest mismatch')
        c.require(policy['milestones']==([81,82] if k[1]==42 else [81]) and policy['evaluation']==['val'] and policy['effective_workers']==0,'Smoke budget/scope mismatch')
        c.require(c.sha(ck.runtime(child)/'epoch_000080/checkpoint.pth')==row['bootstrap'] and c.sha(ck.runtime(child)/'epoch_000080/commit.json')==row['bootstrap_commit_sha256'],'Smoke bootstrap changed')
        result[k]=child
    return result


def parse_migs(value):
    values=value.split(',') if value else []
    c.require(1<=len(values)<=4 and len(set(values))==len(values) and all(MIG.fullmatch(v) for v in values),'Expected 1–4 distinct allocated MIG UUIDs')
    return values


def allocation(*,minimum_seconds=0):
    """Validate active Slurm job, not just nvidia-smi visibility."""
    job=os.environ.get('SLURM_JOB_ID','')
    c.require(job.isdigit(),'Active Slurm allocation required')
    info=subprocess.check_output(['scontrol','show','job','-o',job],text=True)
    c.require(re.search(r'\bJobState=RUNNING\b',info) and PROFILE in info,'Expected running A100 MIG 1g.10gb allocation')
    end=re.search(r'\bEndTime=([^ ]+)',info); node=re.search(r'\bNodeList=([^ ]+)',info)
    c.require(end is not None and node is not None,'Missing allocation deadline or node')
    remaining=int(datetime.fromisoformat(end[1]).timestamp()-time.time())
    c.require(remaining>=minimum_seconds,'Insufficient allocation time')
    c.require(node[1]==socket.gethostname().split('.')[0],'Worker is not on the allocated single node')
    m=re.search(r'\bAllocTRES=([^ ]+)',info); c.require(m is not None,'Missing allocated resources')
    tres=dict(x.split('=',1) for x in m.group(1).split(',') if '=' in x)
    count=int(tres.get('gres/gpu:'+PROFILE,'0')); cpus=int(tres.get('cpu','0'))
    mem=tres.get('mem',''); mm=re.fullmatch(r'(\d+(?:\.\d+)?)([MGTP])',mem)
    c.require(mm is not None,'Unknown allocated host memory')
    gib=float(mm[1])*{'M':1/1024,'G':1,'T':1024,'P':1024**2}[mm[2]]
    devices=parse_migs(os.environ.get('CUDA_VISIBLE_DEVICES',''))
    c.require(count>=len(devices) and cpus>=len(devices) and gib>=8*len(devices),'Insufficient allocated resources')
    return {'job_id':job,'migs':devices,'cpus':cpus,'host_gib':gib,'seconds_remaining':remaining}


@contextmanager
def resource_lock():
    # Prevent overlapping workers from this workflow on the same MIG instance.
    devices=parse_migs(os.environ.get('CUDA_VISIBLE_DEVICES',''))
    c.require(len(devices)==1,'Single MIG UUID required')
    path=c.ROOT.parent/('.t05_02_mig_'+devices[0]+'.lock')
    fd=os.open(str(path),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def single_device(*,minimum_seconds=0):
    import torch
    a=allocation(minimum_seconds=minimum_seconds)
    c.require(len(a['migs'])==1,'Bind exactly one allocated MIG UUID')
    c.require(len(os.sched_getaffinity(0))==1,'Bind worker to exactly one allocated CPU')
    c.require(os.environ.get('OMP_NUM_THREADS')=='1' and os.environ.get('MKL_NUM_THREADS')=='1','Set single-thread runtime')
    c.require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'Single BF16 CUDA device required')
    p=torch.cuda.get_device_properties(0); free,total=torch.cuda.mem_get_info(0)
    c.require('A100' in p.name and 'MIG 1g.10gb' in p.name and (p.major,p.minor)==(8,0) and 9*1024**3<=total<=11*1024**3,'Unexpected GPU profile')
    c.require(free>=8*1024**3,'Insufficient free GPU memory before restoration')
    c.require(torch.__version__.split('+')[0]=='2.5.1' and torch.version.cuda=='12.4' and torch.backends.cudnn.version()==90100,'Historical CUDA runtime differs')
    return dict(a,device=p.name,free_bytes=free,total_bytes=total,pid=os.getpid(),cpu=next(iter(os.sched_getaffinity(0))))


def next_target(epoch):
    return next((e for e in (120,160,200) if e>epoch),None)


def verify_smoke_evidence(*,pristine):
    ident=code_identity(); production=check_production(pristine=pristine); children=smoke_registry(ident)
    rows=[]
    campaign_rows={key(r):r for r in c.load(campaign()/'campaign.json')['runs']}
    for k,child in children.items():
        c.require(campaign_rows[k]['production_commit_sha256']==production[k]['commit_sha256'],'Production bootstrap transaction changed')
        pre=c.load(c.inside(child,'preflight.json'))
        c.require(pre['status']=='PASS' and pre['code']==ident and pre['production_bootstrap']==PINS[k] and pre['smoke_manifest']==c.sha(child/'run_manifest.json') and pre['epoch']==80,'Preflight evidence mismatch')
        c.require(pre['runtime']['effective_workers']==0 and pre['runtime']['precision']=='bf16' and pre['runtime']['batch_size']==8 and pre['runtime']['gradient_accumulation']==1,'Preflight execution profile mismatch')
        c.require(pre['restored']['model_tensors']==205 and pre['restored']['optimizer_slots']==205 and pre['restored']['steps_per_slot']==112000 and pre['restored']['scheduler_epoch']==(80 if k[0]=='exact' else 0) and pre['training_performed'] is False and pre['train_samples']==11200 and pre['val_samples']==1400,'Incomplete GPU restoration evidence')
        records,_=ck.journal(child); expected=82 if k[1]==42 else 81
        c.require(records[-1]['epoch']==expected,'Smoke epoch incomplete: '+str(k))
        epochs=[]
        for r in records[1:]:
            t=r['telemetry']['stage3c']
            c.require(t['code']==ident and t['scope']=='smoke' and t['production_bootstrap']==PINS[k] and t['start_epoch']==r['epoch']-1 and t['target']==r['epoch'] and t['train_samples']==11200 and t['val_samples']==1400 and t['optimizer_steps']==1400,'Smoke telemetry mismatch')
            c.require(t['runtime']['migs'] and len(t['runtime']['migs'])==1 and t['authorization_sha256'] is None and t['runtime']['effective_workers']==0 and t['runtime']['precision']=='bf16' and t['runtime']['batch_size']==8 and t['runtime']['gradient_accumulation']==1,'Smoke resource binding/authorization mismatch')
            tel=r['telemetry']
            c.require(tel['gpu_name']==t['runtime']['device'] and 0<tel['cuda_peak_allocated_bytes']<=tel['cuda_peak_reserved_bytes']<=t['runtime']['total_bytes'] and tel['elapsed_seconds']>0,'Invalid CUDA telemetry')
            epochs.append({'epoch':r['epoch'],'val_joint_accuracy':float(r['row']['val_joint_accuracy']),'elapsed_seconds':tel['elapsed_seconds'],'peak_allocated_bytes':tel['cuda_peak_allocated_bytes'],'peak_reserved_bytes':tel['cuda_peak_reserved_bytes'],'learning_rates':tel['learning_rates'],'mig':t['runtime']['migs'][0]})
        if expected==82:
            c.require(records[1]['telemetry']['stage3c']['invocation']!=records[2]['telemetry']['stage3c']['invocation'],'Resume must use separate invocation')
        state=ck.load_latest(child,readonly=True)
        c.require(state['epoch']==expected,'Smoke latest mismatch')
        rows.append({'arm':k[0],'seed':k[1],'latest':expected,'preflight_sha256':c.sha(child/'preflight.json'),'journal_tip_sha256':c.sha(ck.runtime(child)/f'epoch_{expected:06d}/commit.json'),'bootstrap':PINS[k],'production_commit_sha256':production[k]['commit_sha256'],'smoke_epochs':epochs})
    return {'schema':1,'status':'PASS','code':ident,'campaign_sha256':c.sha(campaign()/'campaign.json'),'runs':rows,'evaluation':['val'],'production_authorized':False}


def accept_smoke():
    with campaign_lock():
        report=verify_smoke_evidence(pristine=True)
        path=campaign()/'acceptance.json'; atomic_json(path,report)
        return dict(report,acceptance_sha256=c.sha(path))


def authorize(phrase,reviewed_sha,quota_gib):
    c.require(phrase==APPROVAL,'Explicit production approval phrase required')
    c.require(quota_gib>=100,'Confirm at least 100 GiB available research-group quota (not df capacity)')
    with campaign_lock():
        report=verify_smoke_evidence(pristine=True); path=campaign()/'acceptance.json'
        c.require(c.sha(path)==reviewed_sha and c.load(path)==report,'Reviewed smoke acceptance hash mismatch')
        approval={'schema':1,'scope':'production','phrase':APPROVAL,'code':report['code'],'acceptance_sha256':reviewed_sha,'bootstrap_pins':{f'{a}/{s}':PINS[a,s] for a,s in MATRIX},'milestones':[120,160,200],'evaluation':['val'],'confirmed_available_quota_gib':quota_gib}
        atomic_json(auth_path(),approval)
        return {'status':'AUTHORIZED','authorization_sha256':c.sha(auth_path()),'training_performed':False}


def verify_authorization(digest,ident=None,selected=None):
    c.require(isinstance(digest,str) and re.fullmatch('[0-9a-f]{64}',digest),'Explicit authorization SHA-256 required')
    path=auth_path(); c.require(not path.is_symlink() and c.sha(path)==digest,'Authorization missing/changed')
    record=c.load(path); ident=code_identity() if ident is None else ident
    c.require(record['schema']==1 and record['scope']=='production' and record['phrase']==APPROVAL and record['code']==ident and record['milestones']==[120,160,200] and record['evaluation']==['val'] and record['confirmed_available_quota_gib']>=100 and record['bootstrap_pins']=={f'{a}/{s}':PINS[a,s] for a,s in MATRIX},'Authorization identity mismatch')
    receipt=campaign()/'acceptance.json'
    c.require(c.sha(receipt)==record['acceptance_sha256'],'Smoke acceptance changed')
    accepted=c.load(receipt)
    c.require(accepted['status']=='PASS' and accepted['code']==ident and accepted['evaluation']==['val'] and tuple(map(key,accepted['runs']))==MATRIX,'Invalid acceptance record')
    c.require(c.sha(campaign()/'campaign.json')==accepted['campaign_sha256'],'Accepted smoke campaign changed')
    for row in accepted['runs']:
        k=key(row); child=c.inside(campaign(),smoke_relative(*k)); end=82 if k[1]==42 else 81
        c.require(row['bootstrap']==PINS[k] and row['latest']==end and c.sha(child/'preflight.json')==row['preflight_sha256'] and c.sha(ck.runtime(child)/f'epoch_{end:06d}/commit.json')==row['journal_tip_sha256'],'Accepted smoke evidence changed')
        if selected==k:
            c.require(ck.journal(child)[0][-1]['epoch']==end,'Accepted smoke journal changed')
    return record


def status_snapshot(scope):
    """Non-authoritative progress view; safe to read while workers commit/prune."""
    c.require(scope in ('smoke','production'),'Unknown scope')
    ident=code_identity()
    children=registered() if scope=='production' else smoke_registry(ident)
    rows=[]
    for k,child in children.items():
        base=ck.runtime(child); entries=sorted(base.glob('epoch_*'))
        c.require(entries,'No committed checkpoint')
        latest=c.load(c.inside(entries[-1],'commit.json'))
        rows.append({'arm':k[0],'seed':k[1],'latest_committed_epoch':latest['epoch'],'val_joint_accuracy':float(latest['row']['val_joint_accuracy']),'best_epoch':latest['best']['epoch'],'target':latest['telemetry'].get('stage3c',{}).get('target'),'pending_directories':len(list(base.glob('.pending-*'))),'preflight_receipt_present':(child/'preflight.json').is_file() if scope=='smoke' else None})
    return {'status':'UNVERIFIED_PROGRESS_ONLY','scope':scope,'runs':rows,'production_authorization_present':auth_path().is_file(),'log_root':str(c.ROOT/'_protocols'/'stage3c-logs'),'note':'Journal tips only; not live process state or full checkpoint verification. Use inventory at quiescence.'}


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('inventory','prepare-smoke','accept-smoke'):
        q=sub.add_parser(mode)
        if mode!='inventory': q.add_argument('--apply',action='store_true',required=True)
    for mode in ('preflight','smoke','production'):
        q=sub.add_parser(mode); q.add_argument('--arm',required=True,choices=['exact','restart25']); q.add_argument('--seed',type=int,required=True,choices=[42,123,2026]); q.add_argument('--execute',action='store_true',required=True)
        if mode!='preflight': q.add_argument('--target',type=int,required=True)
        if mode=='production': q.add_argument('--authorization-sha',required=True)
    q=sub.add_parser('status'); q.add_argument('--scope',choices=['smoke','production'],required=True)
    q=sub.add_parser('authorize-production'); q.add_argument('--phrase',required=True); q.add_argument('--reviewed-sha',required=True); q.add_argument('--quota-gib',type=int,required=True)
    a=p.parse_args()
    if a.mode=='inventory':
        ident=code_identity(); records=check_production(); result={'status':'PASS','code':ident,'runs':[{'arm':k[0],'seed':k[1],'epoch':v['latest'],'bootstrap':v['bootstrap']} for k,v in records.items()]}
    elif a.mode=='status': result=status_snapshot(a.scope)
    elif a.mode=='prepare-smoke': result=prepare_smoke()
    elif a.mode=='accept-smoke': result=accept_smoke()
    elif a.mode=='authorize-production': result=authorize(a.phrase,a.reviewed_sha,a.quota_gib)
    else:
        from .gpu_runtime import worker
        result=worker(a.mode,(a.arm,a.seed),getattr(a,'target',None),getattr(a,'authorization_sha',None))
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
