"""CPU-only synthetic continuation and crash-recovery tests."""
import csv
import copy
from pathlib import Path
import random
import numpy as np
import pytest
import torch
from tools.t05_02 import common as c, bootstrap as b, checkpoints as ck, continuation as co
from tools.t05_02.validation_loader import loaders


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


def state():
    model,opt,sch=objects(); update(model,opt)
    for _ in range(80): sch.step(1.)
    return dict(resume_schema=1,epoch=80,model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),scheduler_state_dict=sch.state_dict(),scaler_state_dict=None,rng_state=rng(),best_metric=.3,best_epoch=70,stagnant=10,metrics_row={'epoch':80,'val_joint_accuracy':.2},metrics_columns=['epoch','val_joint_accuracy'],sampler_protocol='deterministic_per_epoch_seed_v1',stopped=False,metric_mode='max',manifest_sha256='parent',config_sha256='config')


@pytest.mark.parametrize('arm',['exact','restart25'])
def test_transition(arm):
    s=state(); t=b.transition(s,arm,'child','cfg',production=False)
    assert t['manifest_sha256']=='child' and t['config_sha256']=='cfg'
    for key in s['model_state_dict']: assert torch.equal(s['model_state_dict'][key],t['model_state_dict'][key])
    for i,slot in s['optimizer_state_dict']['state'].items():
        for key,v in slot.items(): assert torch.equal(v,t['optimizer_state_dict']['state'][i][key])
    assert t['best_epoch']==70 and t['best_metric']==.3 and t['stagnant']==10
    assert torch.equal(t['rng_state']['torch_cpu'],s['rng_state']['torch_cpu'])
    if arm=='exact': assert t['scheduler_state_dict']==s['scheduler_state_dict'] and t['optimizer_state_dict']['param_groups']==s['optimizer_state_dict']['param_groups']
    else:
        assert [g['lr'] for g in t['optimizer_state_dict']['param_groups']]==list(b.RATES)
        assert t['scheduler_state_dict']['last_epoch']==0 and t['scheduler_state_dict']['best']==float('inf')
        assert [g['lr'] for g in s['optimizer_state_dict']['param_groups']]!=list(b.RATES)


@pytest.mark.parametrize('key,value',[('epoch',79),('sampler_protocol','wrong'),('stopped',True),('scaler_state_dict',{}),('scheduler_state_dict',None),('stagnant',0)])
def test_reject_state(key,value):
    s=state(); s[key]=value
    with pytest.raises(ValueError): b.transition(s,'exact','x','y',production=False)


@pytest.fixture
def child(tmp_path):
    d=tmp_path/'child'; d.mkdir(); (d/'runtime-v1').mkdir()
    best=tmp_path/'best.pth'; best.write_bytes(b'original incumbent')
    c.dump(d/'run_manifest.json',{'run_id':'fixture'}); c.dump(d/'config.resolved.json',{'seed':42,'precision':'fp32','batch_size':8})
    c.dump(d/'parent_provenance.json',{'best':str(best),'best_metric':.3,'pins':{'best_epoch':70,'best_sha256':c.sha(best),'terminal_sha256':'parent'}})
    c.dump(d/'continuation_policy.json',{'arm':'restart25','milestones':[120,160,200]})
    with (d/'history_prefix.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','val_joint_accuracy']); w.writerows((e,.3 if e==70 else .2) for e in range(1,81))
    s=b.transition(state(),'restart25',c.sha(d/'run_manifest.json'),c.sha(d/'config.resolved.json'),production=False)
    ck.commit(d,s,{},production=False)
    return d


def advance(d,score):
    s=ck.load_latest(d,production=False); e=s['epoch']+1
    model,opt,sch=objects(); model.load_state_dict(s['model_state_dict']); opt.load_state_dict(s['optimizer_state_dict']); sch.load_state_dict(s['scheduler_state_dict']); restore(s['rng_state']); update(model,opt); sch.step(1.)
    best,be=(score,e) if score>s['best_metric'] else (s['best_metric'],s['best_epoch'])
    s.update(epoch=e,model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),scheduler_state_dict=sch.state_dict(),rng_state=rng(),best_metric=best,best_epoch=be,stagnant=e-be,metrics_row={'epoch':e,'val_joint_accuracy':score})
    return ck.commit(d,s,{},production=False)


def test_restart_once_and_retention(child):
    advance(child,.4); advance(child,.4); advance(child,.1)
    last=ck.load_latest(child,production=False); assert last['epoch']==83 and last['best_epoch']==81 and last['scheduler_state_dict']['last_epoch']==3
    assert (ck.runtime(child)/'epoch_000081/checkpoint.pth').exists()
    assert not (ck.runtime(child)/'epoch_000082/checkpoint.pth').exists()
    assert (ck.runtime(child)/'epoch_000080/checkpoint.pth').exists()


def test_missing_history_recovery(child):
    advance(child,.1); path=ck.runtime(child)/'moment_epoch_metrics.csv'; expected=path.read_bytes(); path.unlink(); ck.recover(child,production=False); assert path.read_bytes()==expected


def test_divergent_history_rejected(child):
    path=ck.runtime(child)/'moment_epoch_metrics.csv'; path.write_text(path.read_text().replace('80,0.2','80,0.9'))
    with pytest.raises(ValueError,match='diverges'): ck.recover(child,production=False)


def test_orphan_ignored(child):
    (ck.runtime(child)/'.pending-crash').mkdir(); assert ck.load_latest(child,production=False)['epoch']==80


def test_checkpoint_tampering(child):
    (ck.runtime(child)/'epoch_000080/checkpoint.pth').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'): ck.load_latest(child,production=False)


def test_gap_rejected(child):
    (ck.runtime(child)/'epoch_000082').mkdir()
    with pytest.raises(ValueError,match='gap'): ck.journal(child,production=False)


def test_validation_only(tmp_path):
    splits=tmp_path/'splits'; splits.mkdir(); hashes={}; opened=[]
    for split in ('train','val'):
        f=splits/(split+'.csv'); f.write_text(split); hashes[split]=c.sha(f)
    class Fake(torch.utils.data.Dataset):
        def __init__(self,path,*args):
            opened.append(path.name); self.paths=[path.stem+str(i) for i in range(11200 if path.stem=='train' else 1400)]
        def __len__(self): return len(self.paths)
        def __getitem__(self,i): return i
    train,val=loaders(dict(fold=None,moments=[1,2,3],dataset_root=str(tmp_path),seed=42,batch_size=8),hashes,dataset_cls=Fake,pin_memory=False)
    assert opened==['train.csv','val.csv'] and train.num_workers==val.num_workers==0 and train.generator is not None and val.generator is None
    train.generator.manual_seed(123); first=list(iter(train))[0]; train.generator.manual_seed(123); assert torch.equal(first,list(iter(train))[0])


def test_training_gate():
    with pytest.raises(RuntimeError,match='does not authorize'): co.train_segment('unused',120)


@pytest.mark.parametrize('arm',['exact','restart25'])
def test_resume_equivalence(arm):
    s=b.transition(state(),arm,'child','cfg',production=False)
    def restore_objects(s):
        m,o,h=objects(); m.load_state_dict(s['model_state_dict']); o.load_state_dict(copy.deepcopy(s['optimizer_state_dict'])); h.load_state_dict(s['scheduler_state_dict']); restore(s['rng_state']); return m,o,h
    m,o,h=restore_objects(s); update(m,o); h.step(1.); mid=copy.deepcopy(dict(model_state_dict=m.state_dict(),optimizer_state_dict=o.state_dict(),scheduler_state_dict=h.state_dict(),rng_state=rng())); update(m,o); h.step(1.)
    m2,o2,h2=restore_objects(mid); update(m2,o2); h2.step(1.)
    assert all(torch.equal(a,b) for a,b in zip(m.parameters(),m2.parameters())) and h.state_dict()==h2.state_dict()


def test_milestone_retention(child,monkeypatch):
    # Accelerated synthetic milestones, preserving real journal semantics.
    monkeypatch.setattr(ck,'MILESTONES',(82,84,86))
    for score in [.4,.2,.5,.1,.6,.1,.7]: advance(child,score)
    records,protected=ck.journal(child,production=False)
    assert protected=={80,81,82,83,84,85,86,87}
    assert [records[e-80]['best']['epoch'] for e in (82,84,86)]==[81,83,85]


def test_commit_crash_before_publication(child,monkeypatch):
    original=ck.os.rename
    def fail(src,dst): raise OSError('injected before publication')
    monkeypatch.setattr(ck.os,'rename',fail)
    with pytest.raises(OSError,match='injected'): advance(child,.4)
    monkeypatch.setattr(ck.os,'rename',original)
    assert ck.load_latest(child,production=False)['epoch']==80
    assert list(ck.runtime(child).glob('.pending-*'))
    assert advance(child,.4)['epoch']==81


def test_commit_crash_after_publication(child,monkeypatch):
    original=ck.recover
    def fail(*args,**kwargs):
        if kwargs.get('verify_bytes') is False: raise OSError('injected after publication')
        return original(*args,**kwargs)
    monkeypatch.setattr(ck,'recover',fail)
    with pytest.raises(OSError,match='injected'): advance(child,.4)
    monkeypatch.setattr(ck,'recover',original)
    assert ck.load_latest(child,production=False)['epoch']==81
    assert advance(child,.4)['epoch']==82


def test_internal_epoch_engine(child):
    s=ck.load_latest(child,production=False); m,o,h=objects()
    def epoch(loader,model,criterion,device,weights,optimizer=None,**kwargs):
        if optimizer is not None: update(model,optimizer)
        return {'loss':1.,'accuracy':.2}
    last=co.run_epochs(child,120,m,o,h,None,'cpu',None,None,state=s,record_fn=lambda e,tr,va,opt:dict(epoch=e,val_joint_accuracy=va['accuracy']),run_epoch=epoch,telemetry_start=lambda d:0,telemetry_fn=lambda *args:{},seed_loader=lambda *args:None,capture_rng=rng,restore_rng=restore,production=False)
    assert last['epoch']==120 and last['best']['kind']=='parent' and last['extension_best']['epoch']==81
    assert ck.load_latest(child,production=False)['scheduler_state_dict']['last_epoch']==40
    assert ck.journal(child,production=False)[1]=={80,81,120}


@pytest.mark.parametrize('arm',['exact','restart25'])
def test_serialized_transition(tmp_path,arm):
    s=state(); t=b.transition(s,arm,'child','cfg',production=False)
    f=tmp_path/'child.pth'; torch.save(t,f)
    loaded=torch.load(f,map_location='cpu',weights_only=False)
    assert b.equal_state(t,loaded)
    loaded['model_state_dict'][next(iter(loaded['model_state_dict']))].add_(1)
    assert not b.equal_state(t,loaded)


def test_reject_duplicate_bootstrap(child):
    s=ck.load_latest(child,production=False)
    with pytest.raises(ValueError,match='already committed'): ck.commit(child,s,{},production=False)


def test_journal_metadata_tamper(child):
    advance(child,.4)
    path=ck.runtime(child)/'epoch_000080/commit.json'
    d=c.load(path); d['telemetry']={'tampered':True}; path.unlink(); c.dump(path,d)
    with pytest.raises(ValueError,match='chain'): ck.journal(child,production=False)


def test_target_guard(child):
    m,o,h=objects(); s=ck.load_latest(child,production=False)
    with pytest.raises(ValueError,match='next approved milestone'):
        co.run_epochs(child,160,m,o,h,None,'cpu',None,None,state=s,record_fn=None,run_epoch=None,telemetry_start=None,telemetry_fn=None,seed_loader=None,capture_rng=None,restore_rng=None,production=False)


def test_exclusive_lock(tmp_path):
    child=tmp_path/'T05'/'experiment'/'exact'/'seed-42'/'run'
    child.mkdir(parents=True)
    with ck.lock(child):
        with pytest.raises(BlockingIOError):
            with ck.lock(child): pass
    with ck.lock(child): pass


def test_retained_parent_tampering(child):
    prov=c.load(child/'parent_provenance.json'); Path(prov['best']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='incumbent changed'): ck.journal(child,production=False)


@pytest.mark.parametrize(
    "relative,historical,current,allowed",
    [
        ("data/__init__.py", b"", None, True),
        ("models/__init__.py", b"", None, True),
        ("train_utils/__init__.py", b"", None, True),
        ("data/__init__.py", b"", b"", True),
        ("data/__init__.py", b"", b"# changed", False),
        ("data/__init__.py", b"# nonempty", None, False),
        ("other/__init__.py", b"", None, False),
        ("data/moment_loader.py", b"original", None, False),
        ("data/moment_loader.py", b"original", b"changed", False),
        ("data/moment_loader.py", b"original", b"original", True),
    ],
)
def test_historical_source_compatibility(
    tmp_path, monkeypatch, relative,
    historical, current, allowed
):
    import hashlib
    import json
    from tools.t05_02 import continuation as engine

    repo = tmp_path / "repo"
    child = tmp_path / "child"

    repo.mkdir()
    child.mkdir()

    monkeypatch.setattr(engine.c, "REPO", repo)

    snapshot = child / "source" / relative
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(historical)

    digest = hashlib.sha256(historical).hexdigest()

    (child / "source_manifest.json").write_text(
        json.dumps({relative: digest})
    )

    if current is not None:
        target = repo / relative
        target.parent.mkdir(parents=True)
        target.write_bytes(current)

    if allowed:
        engine.validate_runtime_source(child)
    else:
        with pytest.raises(ValueError):
            engine.validate_runtime_source(child)


def test_historical_snapshot_tampering(tmp_path, monkeypatch):
    import hashlib
    import json
    from tools.t05_02 import continuation as engine

    repo = tmp_path / "repo"
    child = tmp_path / "child"

    repo.mkdir()
    child.mkdir()

    monkeypatch.setattr(engine.c, "REPO", repo)

    relative = "data/__init__.py"
    snapshot = child / "source" / relative
    snapshot.parent.mkdir(parents=True)

    snapshot.write_bytes(b"# altered snapshot")

    (child / "source_manifest.json").write_text(
        json.dumps({
            relative: hashlib.sha256(b"").hexdigest()
        })
    )

    with pytest.raises(ValueError):
        engine.validate_runtime_source(child)
