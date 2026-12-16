"""CPU-only tests for Stage 3C; real CUDA acceptance is a separate HPC gate."""
import copy
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.t05_02 import bootstrap as b, checkpoints as ck, common as c, continuation as co
from tools.t05_02 import stage3c as sc, gpu_runtime as gpu, orchestrate as orch


MIGS=[f'MIG-00000000-0000-0000-0000-{i:012d}' for i in range(1,5)]


def test_pinned_engine_bytes():
    assert co.engine_hashes()==sc.ENGINE
    assert len(sc.PINS)==6 and len(set(sc.PINS.values()))==6
    assert all(len(x)==64 for x in sc.PINS.values())
    assert sc.BASE=='22506e8d4508ecb2402776dd34f3a7b0c22ec105'


@pytest.mark.parametrize('value',['','0','GPU-abc',MIGS[0]+','+MIGS[0],','.join(MIGS+[MIGS[0]]),MIGS[0]+',  '+MIGS[1],'MIG-not-uuid'])
def test_mig_reject(value):
    with pytest.raises(ValueError): sc.parse_migs(value)


@pytest.mark.parametrize('n',[1,2,3,4])
def test_mig_parse(n): assert sc.parse_migs(','.join(MIGS[:n]))==MIGS[:n]


@pytest.mark.parametrize('parallel,expected',[(1,[1]*6),(2,[2,2,2]),(3,[3,3]),(4,[4,2])])
def test_schedule(parallel,expected):
    waves=orch.schedule(orch.ORDER,MIGS,[0,1,2,3],parallel)
    assert list(map(len,waves))==expected
    assert [(r['arm'],r['seed']) for wave in waves for r in wave]==list(orch.ORDER)
    for wave in waves:
        assert len({r['mig'] for r in wave})==len({r['cpu'] for r in wave})==len(wave)


@pytest.mark.parametrize('devices,cpus,n',[(MIGS,[0,0],2),([MIGS[0]]*2,[0,1],2),([],[],1),(MIGS,[0],0),(MIGS,[0],5)])
def test_schedule_reject(devices,cpus,n):
    with pytest.raises(ValueError): orch.schedule(orch.ORDER,devices,cpus,n)


@pytest.mark.parametrize('epoch,target',[(80,120),(81,120),(119,120),(120,160),(159,160),(160,200),(199,200),(200,None)])
def test_milestone(epoch,target): assert sc.next_target(epoch)==target


def test_command_preserves_separation():
    row={'arm':'exact','seed':42,'mig':MIGS[0],'cpu':3}
    args=orch.command(row,'resume',82,None)
    assert args[:3]==['taskset','-c','3'] and 'smoke' in args and '82' in args and '--authorization-sha' not in args
    args=orch.command(row,'production',120,'a'*64)
    assert 'production' in args and args[-2:]==['--authorization-sha','a'*64]
    assert 'sbatch' not in args


@pytest.fixture
def root(tmp_path,monkeypatch):
    root=tmp_path/'production'; root.mkdir(); (root/'_protocols').mkdir()
    monkeypatch.setattr(c,'ROOT',root)
    return root


def test_atomic_receipt_is_exclusive(root):
    path=root/'receipt.json'; sc.atomic_json(path,{'one':1})
    with pytest.raises(FileExistsError): sc.atomic_json(path,{'one':2})
    assert c.load(path)=={'one':1} and not list(root.glob('.receipt-*'))


def test_atomic_receipt_reject_nonfinite(root):
    with pytest.raises(ValueError): sc.atomic_json(root/'receipt.json',{'loss':float('nan')})
    assert not (root/'receipt.json').exists() and not list(root.glob('.receipt-*'))


def test_campaign_symlink_rejected(root,tmp_path):
    (root/'_smoke').symlink_to(tmp_path,target_is_directory=True)
    with pytest.raises(ValueError): sc.campaign()


def test_campaign_lock_exclusive(root):
    with sc.campaign_lock():
        with pytest.raises(BlockingIOError):
            with sc.campaign_lock(): pass


def test_resource_lock_exclusive(root,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',MIGS[0])
    with sc.resource_lock():
        with pytest.raises(BlockingIOError):
            with sc.resource_lock(): pass
    with sc.resource_lock(): pass


def mock_alloc(monkeypatch,*,count=4,cpus=4,mem='64G',state='RUNNING',node='csc1',end=None,visible=None,profile=None):
    monkeypatch.setenv('SLURM_JOB_ID','43567175')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',','.join(MIGS) if visible is None else visible)
    monkeypatch.setattr(sc.socket,'gethostname',lambda:'csc1')
    end=end or (datetime.now()+timedelta(hours=10)).isoformat(timespec='seconds')
    profile=profile or sc.PROFILE
    info=f'JobId=43567175 JobState={state} NodeList={node} EndTime={end} AllocTRES=cpu={cpus},mem={mem},node=1,gres/gpu={count},gres/gpu:{profile}={count}'
    monkeypatch.setattr(sc.subprocess,'check_output',lambda *a,**kw:info)


def test_allocation_matches_hpc(monkeypatch):
    mock_alloc(monkeypatch)
    a=sc.allocation(minimum_seconds=3600)
    assert a['migs']==MIGS and a['cpus']==4 and a['host_gib']==64 and a['seconds_remaining']>3600


@pytest.mark.parametrize('kwargs',[{'count':3},{'cpus':2},{'mem':'16G'},{'state':'PENDING'},{'node':'wrong'},{'profile':'other'},{'end':'2000-01-01T00:00:00'},{'visible':'0'}])
def test_allocation_fail_closed(monkeypatch,kwargs):
    mock_alloc(monkeypatch,**kwargs)
    with pytest.raises(ValueError): sc.allocation(minimum_seconds=300)


def test_allocation_requires_slurm(monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID',raising=False)
    with pytest.raises(ValueError): sc.allocation()


def test_single_device_requires_one_uuid(monkeypatch):
    mock_alloc(monkeypatch)
    with pytest.raises(ValueError,match='one allocated MIG'): sc.single_device()


def test_single_device_requires_single_cpu(monkeypatch):
    mock_alloc(monkeypatch,visible=MIGS[0]); monkeypatch.setattr(sc.os,'sched_getaffinity',lambda _: {1,2})
    with pytest.raises(ValueError,match='one allocated CPU'): sc.single_device()


def objects():
    model=torch.nn.ModuleList([torch.nn.Linear(1,1,bias=False) for _ in range(3)])
    opt=torch.optim.AdamW([{'params':m.parameters(),'name':name,'lr':lr} for m,name,lr in zip(model,b.NAMES,[1e-7,1e-6,1e-6])],weight_decay=.01)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=4,min_lr=1e-8)
    return model,opt,sch


def rng(): return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=None)


def restore(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch_cpu'])


def update(model,opt):
    opt.zero_grad(); loss=sum(m(torch.rand(1,1)).square().sum() for m in model); loss.backward(); opt.step(); return float(loss.detach())


def tiny_parent(path,arm,seed):
    path.mkdir(parents=True); ck.runtime(path).mkdir(); (path/'source').mkdir()
    (path/'source'/'config.py').write_text('# immutable fixture\n')
    c.dump(path/'source_manifest.json',c.tree(path/'source'))
    best=path.parent/'best.pth'; best.write_bytes(b'original incumbent')
    c.dump(path/'run_manifest.json',{'run_id':'fixture','seed':seed,'arm':arm,'execution_authorized':False})
    c.dump(path/'config.resolved.json',{'seed':seed,'precision':'fp32','batch_size':8})
    c.dump(path/'parent_provenance.json',{'best':str(best),'best_metric':.3,'pins':{'best_epoch':70,'best_sha256':c.sha(best),'terminal_sha256':'parent'}})
    c.dump(path/'continuation_policy.json',{'arm':arm,'milestones':[120,160,200],'evaluation':['val'],'effective_workers':0})
    with (path/'history_prefix.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','val_joint_accuracy']); w.writerows((e,.3 if e==70 else .2) for e in range(1,81))
    sc.copy_bytes(path/'history_prefix.csv',path/'moment_epoch_metrics.csv')
    model,opt,sch=objects(); update(model,opt)
    for _ in range(80): sch.step(1.)
    state=dict(resume_schema=1,epoch=80,model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),scheduler_state_dict=sch.state_dict(),scaler_state_dict=None,rng_state=rng(),best_metric=.3,best_epoch=70,stagnant=10,metrics_row={'epoch':80,'val_joint_accuracy':.2},metrics_columns=['epoch','val_joint_accuracy'],sampler_protocol='deterministic_per_epoch_seed_v1',stopped=False,metric_mode='max',manifest_sha256='parent',config_sha256='config')
    state=b.transition(state,arm,c.sha(path/'run_manifest.json'),c.sha(path/'config.resolved.json'),production=False)
    ck.commit(path,state,{},production=False)
    return state


@pytest.mark.parametrize('arm,seed',[('exact',42),('restart25',42),('exact',123),('restart25',2026)])
def test_smoke_copy_isolation_and_lineage(tmp_path,arm,seed):
    parent=tmp_path/'original'; state=tiny_parent(parent,arm,seed)
    before=c.tree(parent); child=tmp_path/'smoke'/sc.smoke_relative(arm,seed)
    try:
        rec=sc.make_smoke_child(parent,child,(arm,seed),production=False)
        actual=ck.load_latest(child,production=False,readonly=True)
        expected=dict(state,manifest_sha256=c.sha(child/'run_manifest.json'),config_sha256=c.sha(child/'config.resolved.json'))
        assert b.equal_state(actual,expected)
        assert rec['restart_applied']==(arm=='restart25')
        assert c.load(child/'continuation_policy.json')['milestones']==([81,82] if seed==42 else [81])
        assert c.load(child/'run_manifest.json')['production_bootstrap_sha256']==before['runtime-v1/epoch_000080/checkpoint.pth']
        assert c.tree(parent)==before
        assert (ck.runtime(child)/'epoch_000080/checkpoint.pth').stat().st_ino!=(ck.runtime(parent)/'epoch_000080/checkpoint.pth').stat().st_ino
        assert (child/'source'/'config.py').stat().st_mode & 0o222==0
        assert (child/'source').stat().st_mode & 0o222==0
    finally:
        if (child/'source').exists(): (child/'source').chmod(0o755)


@pytest.mark.parametrize('arm',['exact','restart25'])
def test_smoke_real_engine_resume_cpu(tmp_path,arm):
    parent=tmp_path/'original'; tiny_parent(parent,arm,42); before=c.tree(parent)
    child=tmp_path/'smoke'/sc.smoke_relative(arm,42)
    try:
        sc.make_smoke_child(parent,child,(arm,42),production=False)
        for target in (81,82):
            # Fresh model, optimizer, scheduler and load_latest for each invocation.
            model,opt,sch=objects(); state=ck.load_latest(child,production=False)
            def epoch(loader,model,criterion,device,weights,optimizer=None,**kw):
                loss=update(model,optimizer) if optimizer else .5
                return {'loss':loss,'accuracy':.25}
            result=co.run_epochs(child,target,model,opt,sch,None,'cpu',None,None,state=state,record_fn=lambda e,tr,va,opt:{'epoch':e,'val_joint_accuracy':va['accuracy']},run_epoch=epoch,telemetry_start=lambda _:0,telemetry_fn=lambda *a:{},seed_loader=lambda *a:None,capture_rng=rng,restore_rng=restore,production=False)
            assert result['epoch']==target
            assert c.tree(parent)==before
        final=ck.load_latest(child,production=False,readonly=True)
        assert final['scheduler_state_dict']['last_epoch']==(82 if arm=='exact' else 2)
        assert all(float(slot['step'])==3 for slot in final['optimizer_state_dict']['state'].values())
        assert ck.journal(child,production=False)[0][-1]['epoch']==82
        assert ck.journal(parent,production=False)[0][-1]['epoch']==80
    finally:
        if (child/'source').exists(): (child/'source').chmod(0o755)


@pytest.fixture
def evidence(root,monkeypatch):
    ident={'commit':'fixture','files':{},'engine':sc.ENGINE}
    monkeypatch.setattr(sc,'code_identity',lambda:ident)
    campaign=sc.campaign(); campaign.mkdir(parents=True)
    children={}; prod={}; records={}; campaign_rows=[]
    for k in sc.MATRIX:
        d=campaign/sc.smoke_relative(*k); d.mkdir(parents=True); children[k]=d
        c.dump(d/'run_manifest.json',{'id':str(k)})
        prod[k]={'commit_sha256':'production-'+str(k)}
        campaign_rows.append({'arm':k[0],'seed':k[1],'production_commit_sha256':prod[k]['commit_sha256']})
        c.dump(d/'preflight.json',dict(status='PASS',code=ident,production_bootstrap=sc.PINS[k],smoke_manifest=c.sha(d/'run_manifest.json'),epoch=80,restored={'model_tensors':205,'optimizer_slots':205,'steps_per_slot':112000,'scheduler_epoch':80 if k[0]=='exact' else 0},training_performed=False,train_samples=11200,val_samples=1400,runtime={'effective_workers':0,'precision':'bf16','batch_size':8,'gradient_accumulation':1}))
        rs=[{'epoch':80}]
        for e in range(81,83 if k[1]==42 else 82):
            tele={'stage3c':{'code':ident,'scope':'smoke','production_bootstrap':sc.PINS[k],'start_epoch':e-1,'target':e,'train_samples':11200,'val_samples':1400,'optimizer_steps':1400,'invocation':str(e),'authorization_sha256':None,'runtime':{'migs':[MIGS[0]],'device':'A100 MIG 1g.10gb','total_bytes':100,'effective_workers':0,'precision':'bf16','batch_size':8,'gradient_accumulation':1}},'gpu_name':'A100 MIG 1g.10gb','cuda_peak_allocated_bytes':20,'cuda_peak_reserved_bytes':40,'elapsed_seconds':10,'learning_rates':{'backbone':1e-7}}
            r={'epoch':e,'telemetry':tele,'row':{'val_joint_accuracy':'.2'}}; rs.append(r)
            p=ck.runtime(d)/f'epoch_{e:06d}'; p.mkdir(parents=True); c.dump(p/'commit.json',r)
        records[d]=rs
    c.dump(campaign/'campaign.json',{'runs':campaign_rows})
    monkeypatch.setattr(sc,'check_production',lambda **kw:prod)
    monkeypatch.setattr(sc,'smoke_registry',lambda *a,**kw:children)
    monkeypatch.setattr(ck,'journal',lambda d,**kw:(records[d],set()))
    monkeypatch.setattr(ck,'load_latest',lambda d,**kw:{'epoch':records[d][-1]['epoch']})
    return ident,children,records


def test_accept_and_authorize(evidence):
    ident,_,_=evidence
    report=sc.accept_smoke(); assert report['status']=='PASS' and not report['production_authorized'] and len(report['runs'])==6
    assert sum(len(r['smoke_epochs']) for r in report['runs'])==8
    assert not sc.auth_path().exists()
    auth=sc.authorize(sc.APPROVAL,report['acceptance_sha256'],100)
    assert auth['status']=='AUTHORIZED' and auth['training_performed'] is False
    assert sc.verify_authorization(auth['authorization_sha256'],ident)['scope']=='production'
    with pytest.raises(FileExistsError): sc.authorize(sc.APPROVAL,report['acceptance_sha256'],100)


@pytest.mark.parametrize('phrase,quota,sha',[('yes',100,'correct'),(sc.APPROVAL,99,'correct'),(sc.APPROVAL,100,'0'*64)])
def test_authorization_rejects_unreviewed(evidence,phrase,quota,sha):
    report=sc.accept_smoke()
    with pytest.raises(ValueError): sc.authorize(phrase,report['acceptance_sha256'] if sha=='correct' else sha,quota)
    assert not sc.auth_path().exists()


@pytest.mark.parametrize('kind',['missing_epoch','same_invocation','wrong_steps','wrong_scope','wrong_gpu','wrong_preflight','wrong_parent_transaction'])
def test_acceptance_fail_closed(evidence,kind):
    _,children,records=evidence; child=children['exact',42]; rs=records[child]
    if kind=='missing_epoch': rs.pop()
    elif kind=='same_invocation': rs[2]['telemetry']['stage3c']['invocation']=rs[1]['telemetry']['stage3c']['invocation']
    elif kind=='wrong_steps': rs[1]['telemetry']['stage3c']['optimizer_steps']=1399
    elif kind=='wrong_scope': rs[1]['telemetry']['stage3c']['scope']='production'
    elif kind=='wrong_gpu': rs[1]['telemetry']['cuda_peak_reserved_bytes']=101
    elif kind=='wrong_preflight':
        p=child/'preflight.json'; pre=c.load(p); pre['restored']['scheduler_epoch']=0; p.write_text(json.dumps(pre))
    elif kind=='wrong_parent_transaction':
        p=sc.campaign()/'campaign.json'; plan=c.load(p); plan['runs'][0]['production_commit_sha256']='changed'; p.write_text(json.dumps(plan))
    with pytest.raises(ValueError): sc.accept_smoke()
    assert not (sc.campaign()/'acceptance.json').exists()


@pytest.mark.parametrize('kind',['auth_hash','acceptance','campaign','preflight','journal','code'])
def test_production_authorization_tamper(evidence,kind):
    ident,children,_=evidence; report=sc.accept_smoke(); auth=sc.authorize(sc.APPROVAL,report['acceptance_sha256'],100); digest=auth['authorization_sha256']
    child=children['exact',42]
    if kind=='auth_hash': digest='0'*64
    elif kind=='acceptance': (sc.campaign()/'acceptance.json').write_text('{}')
    elif kind=='campaign': (sc.campaign()/'campaign.json').write_text('{}')
    elif kind=='preflight': (child/'preflight.json').write_text('{}')
    elif kind=='journal': (ck.runtime(child)/'epoch_000082/commit.json').write_text('{}')
    elif kind=='code': ident=dict(ident,commit='other')
    with pytest.raises(ValueError): sc.verify_authorization(digest,ident)


def test_production_worker_gate_before_historical_imports(root,monkeypatch):
    monkeypatch.setattr(sc,'code_identity',lambda:{})
    with pytest.raises(ValueError,match='authorization'): gpu.worker('production',('exact',42),120,None)
    assert not sc.auth_path().exists()


def test_smoke_worker_cannot_receive_production_auth(root,monkeypatch):
    monkeypatch.setattr(sc,'code_identity',lambda:{})
    with pytest.raises(ValueError,match='Smoke cannot'): gpu.worker('smoke',('exact',42),81,'a'*64)


def test_select_jobs_resumes_partial_segments(tmp_path,monkeypatch):
    registry={k:tmp_path/str(k) for k in sc.MATRIX}; epochs={d:80 for d in registry.values()}
    epochs[registry['exact',42]]=120; epochs[registry['restart25',42]]=91
    monkeypatch.setattr(ck,'journal',lambda d,**kw:([{'epoch':epochs[d]}],set()))
    jobs=orch.select_jobs('production',120,registry)
    assert ('exact',42) not in jobs and ('restart25',42) in jobs and len(jobs)==5
    with pytest.raises(ValueError): orch.select_jobs('production',160,registry)


def test_run_wave_binds_processes_without_submitting(tmp_path,monkeypatch):
    seen=[]
    def fake(args,**kw):
        seen.append((args,kw['env'])); return SimpleNamespace(wait=lambda:0,poll=lambda:0)
    monkeypatch.setattr(orch.subprocess,'Popen',fake)
    wave=orch.schedule(orch.ORDER,MIGS,[0,1,2,3],4)[0]
    results=orch.run_wave(wave,'smoke',81,None,tmp_path)
    assert len(results)==4 and all(r['returncode']==0 for r in results)
    for row,(args,env) in zip(wave,seen):
        assert env['CUDA_VISIBLE_DEVICES']==row['mig'] and env['OMP_NUM_THREADS']==env['MKL_NUM_THREADS']=='1'
        assert args[:3]==['taskset','-c',str(row['cpu'])] and 'sbatch' not in args


def test_run_wave_records_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(orch.subprocess,'Popen',lambda *a,**kw:SimpleNamespace(wait=lambda:9,poll=lambda:9))
    wave=orch.schedule(orch.ORDER,MIGS,[0,1,2,3],1)[0]
    assert orch.run_wave(wave,'preflight',None,None,tmp_path)[0]['returncode']==9


def test_cli_requires_explicit_execute(monkeypatch):
    monkeypatch.setattr(sys,'argv',['stage3c','smoke','--arm','exact','--seed','42','--target','81'])
    with pytest.raises(SystemExit) as exc: sc.main()
    assert exc.value.code==2


def test_cli_requires_production_auth(monkeypatch):
    monkeypatch.setattr(sys,'argv',['stage3c','production','--arm','exact','--seed','42','--target','120','--execute'])
    with pytest.raises(SystemExit) as exc: sc.main()
    assert exc.value.code==2


@pytest.mark.parametrize('bad',[None,'memory','profile','bf16','version','devices'])
def test_single_device_runtime_mock(monkeypatch,bad):
    mock_alloc(monkeypatch,visible=MIGS[0]); monkeypatch.setattr(sc.os,'sched_getaffinity',lambda _:{2})
    monkeypatch.setenv('OMP_NUM_THREADS','1'); monkeypatch.setenv('MKL_NUM_THREADS','1')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2 if bad=='devices' else 1)
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:bad!='bf16')
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:SimpleNamespace(name='A100 MIG 1g.10gb' if bad!='profile' else 'other',major=8,minor=0))
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda _:((7 if bad=='memory' else 9)*1024**3,10*1024**3))
    monkeypatch.setattr(torch,'__version__','2.10.0' if bad=='version' else '2.5.1')
    monkeypatch.setattr(torch.version,'cuda','12.4'); monkeypatch.setattr(torch.backends.cudnn,'version',lambda:90100)
    if bad is None:
        r=sc.single_device(); assert r['migs']==[MIGS[0]] and r['cpu']==2
    else:
        with pytest.raises(ValueError): sc.single_device()


def test_selected_authorization_rechecks_smoke_journal(evidence):
    ident,children,records=evidence; report=sc.accept_smoke(); auth=sc.authorize(sc.APPROVAL,report['acceptance_sha256'],100)
    k=('exact',42)
    assert sc.verify_authorization(auth['authorization_sha256'],ident,selected=k)['scope']=='production'
    records[children[k]].pop()
    with pytest.raises(ValueError,match='journal changed'): sc.verify_authorization(auth['authorization_sha256'],ident,selected=k)


def test_production_inventory_uses_pinned_checkpoint(root,monkeypatch):
    child=root/'child'; child.mkdir(); base=ck.runtime(child); base.mkdir(); epoch=base/'epoch_000080'; epoch.mkdir()
    (epoch/'checkpoint.pth').write_bytes(b'fixture'); (epoch/'commit.json').write_text('{}')
    (base/'moment_epoch_metrics.csv').write_text('epoch,val_joint_accuracy\n80,0.2\n')
    k=('exact',42); r={'epoch':80,'checkpoint_sha256':sc.PINS[k],'telemetry':{'implementation_commit':sc.BASE,'runtime_source_hashes':sc.ENGINE,'training_performed':False}}
    monkeypatch.setattr(ck,'journal',lambda *a,**kw:([r],{80})); monkeypatch.setattr(ck,'read_prefix',lambda d:(['epoch','val_joint_accuracy'],[{'epoch':'80','val_joint_accuracy':'0.2'}]))
    assert sc.check_one_production(k,child,True)['latest']==80
    (base/'extra.txt').write_text('bad')
    with pytest.raises(ValueError,match='inventory'): sc.check_one_production(k,child,True)
    (base/'extra.txt').unlink(); r['checkpoint_sha256']='wrong'
    with pytest.raises(ValueError,match='lineage'): sc.check_one_production(k,child,True)


@pytest.mark.parametrize('fail',[False,True])
def test_campaign_publication_is_atomic(root,monkeypatch,fail):
    ident={'commit':'fixture','files':{},'engine':sc.ENGINE}; monkeypatch.setattr(sc,'code_identity',lambda:ident)
    parents={}; before={}; pins={}; manifests={}
    for k in sc.MATRIX:
        d=root/k[0]/str(k[1])/'original'; tiny_parent(d,*k)
        before[d]=c.tree(d); pins[k]=before[d]['runtime-v1/epoch_000080/checkpoint.pth']; manifests[k]=c.sha(d/'run_manifest.json')
        parents[k]={'child':d,'latest':80,'bootstrap':pins[k],'commit_sha256':c.sha(ck.runtime(d)/'epoch_000080/commit.json')}
    monkeypatch.setattr(sc,'PINS',pins); monkeypatch.setattr(ck,'PREPARED_MANIFESTS',manifests)
    monkeypatch.setattr(sc,'check_production',lambda **kw:parents)
    original=sc.make_smoke_child
    def make(parent,child,k):
        if fail and k==('exact',123): raise RuntimeError('simulated copy interruption')
        return original(parent,child,k,production=False)
    monkeypatch.setattr(sc,'make_smoke_child',make)
    try:
        if fail:
            with pytest.raises(RuntimeError): sc.prepare_smoke()
            assert not sc.campaign().exists() and len(list((root/'_smoke').glob('.stage3c-pending-*')))==1
        else:
            assert sc.prepare_smoke()['smoke_children']==6
            assert len(sc.smoke_registry(ident))==6
            with pytest.raises(ValueError,match='campaign exists'): sc.prepare_smoke()
        assert all(c.tree(d)==tree for d,tree in before.items())
    finally:
        # Only synthetic copies: allow pytest to remove read-only source dirs.
        for source in (root/'_smoke').rglob('source'):
            if source.is_dir(): source.chmod(0o755)
