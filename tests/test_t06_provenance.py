import copy
import csv
import json
import subprocess
from pathlib import Path
import numpy as np
import pytest
from tools.t06 import common
from tools.t06.audit_provenance import (audit_history, verify_cache, RUNS, EVAL, ARCHIVE, PLAN, INITIALIZERS)


def put(root,rel,raw):
    path=root/rel; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(raw); return common.sha(path)


def put_json(root,rel,value): return put(root,rel,common.json_bytes(value))


@pytest.fixture
def fake_history(tmp_path):
    p=common.load(common.REPO/common.PROTOCOL_REL); repo=tmp_path/'repo'; repo.mkdir(); rs=tmp_path/'rs'; rs.mkdir()
    def git(*args): return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.DEVNULL).decode().strip()
    git('init'); git('config','user.email','synthetic@example.invalid'); git('config','user.name','Synthetic fixture')
    src=b'# synthetic source\n'; source_sha=put(repo,'models/example.py',src)
    git('add','.'); git('commit','-m','Historical synthetic implementation'); p['historical_commit']=git('rev-parse','HEAD')
    p['historical']['sources_per_run']=5
    labels={f'sample{i:02d}':(i//5,i%5) for i in range(35)}
    legacy={x for x,(a,q) in labels.items() if a in (0,2,4) and q in (0,1,2,3)}
    ids=list(labels); ya=np.array([labels[i][0] for i in ids],dtype=np.int64); yq=np.array([labels[i][1] for i in ids],dtype=np.int64)
    parents={}; pins={}; references=[]; recs=[]
    for ix,seed in enumerate(p['training']['seeds']):
        k=str(seed); ref=p['historical']['references'][k]; ep=ref['best_epoch']; ref['cache_index']=ix; ref['joint_correct']=7+ix
        runid=f't04-07-clip-s4-e3-seed{seed}-ce-physical-mae-lambda0p5-prod-v1'
        run=rs/f'training_output/T04/t04_07_loss_pilot/clip/S4/E3/seed-{seed}/{runid}'; run.mkdir(parents=True)
        best=f'sessions/session-001/checkpoints/best_epoch_{ep:06d}.pth'; terminal='sessions/session-001/checkpoints/epoch_000080.pth'
        ck=put(run,best,f'synthetic best {seed}'.encode()); ref['checkpoint_sha256']=ck
        t=put(run,terminal,f'synthetic terminal {seed}'.encode())
        cfg={key:p['training'][key] for key in ('model','strategy','moments','checkpoint','checkpoint_revision','epochs','batch_size','gradient_accumulation','precision','optimizer','learning_rates','scheduler','training_protocol')}
        cfg.update(seed=seed,moment_loss={'type':'ce_physical_mae','mae_weight':.5})
        ch=put_json(run,'config.resolved.json',cfg); mh=put_json(run,'run_manifest.json',{'synthetic':True})
        history=run/'moment_epoch_metrics.csv'
        with history.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['epoch','val_joint_accuracy']); w.writeheader()
            for e in range(1,81): w.writerow({'epoch':e,'val_joint_accuracy':ref['joint_correct']/35 if e==ep else 0.0})
        pin=dict(best_epoch=ep,best_sha256=ck,terminal_sha256=t,config_sha256=ch,history_sha256=common.sha(history),manifest_sha256=mh,config=cfg)
        pins[k]=pin
        hashes={'models/example.py':put(run,'source/models/example.py',src),'config.original.yml':put(run,'source/config.original.yml',str(seed).encode())}
        for rel in INITIALIZERS: hashes[rel]=put(run,'source/'+rel,b'')
        parents[k]=dict(pins=pin,run_id=runid,run_directory=str(run),best=str(run/best),terminal=str(run/terminal),history=str(history),best_metric=ref['joint_correct']/35,effective_workers=0,source_hashes=hashes)
        references.append(dict(arm='historical',seed=seed,budget=80,kind='cumulative_best',epoch=ep,checkpoint_sha256=ck))
        cache=rs/EVAL/'cache'/ck; cache.mkdir(parents=True)
        np.savez(cache/'predictions.npz',sample_ids=np.asarray(ids),true_alpha=ya,true_q0=yq,alpha_logits=np.zeros((35,7),dtype=np.float32),q0_logits=np.zeros((35,5),dtype=np.float32))
        ref['predictions_sha256']=common.sha(cache/'predictions.npz')
    plan=dict(seeds=p['training']['seeds'],evaluation=['val'],historical_commit=p['historical_commit'],split_hashes=p['split_hashes'],parents=pins)
    p['historical']['plan_sha256']=put_json(repo,PLAN,plan); git('add','.'); git('commit','-m','Pin synthetic plan'); p['base_commit']=git('rev-parse','HEAD')
    p['historical']['baseline_sha256']=put_json(rs,RUNS+'/baseline_audit.json',dict(status='PASS',parents=parents))
    m=dict(split='val',split_sha256=p['split_hashes']['val'],class_values=p['full'],references=references,checkpoints=references)
    msha=put_json(rs,EVAL+'/evaluation_manifest.json',m); put_json(rs,ARCHIVE+'/evaluation_manifest.json',m); p['historical']['evaluation_manifest_sha256']=msha
    for seed in p['training']['seeds']:
        ref=p['historical']['references'][str(seed)]; ck=ref['checkpoint_sha256']
        receipt=dict(status='PASS',split='val',checkpoint_sha256=ck,manifest_sha256=msha,predictions_sha256=ref['predictions_sha256'],training_performed=False,test_evaluated=False)
        ref['receipt_sha256']=put_json(rs,EVAL+'/cache/'+ck+'/receipt.json',receipt)
        recs.append(dict(checkpoint_sha256=ck,index=ref['cache_index'],predictions_sha256=ref['predictions_sha256'],receipt_sha256=ref['receipt_sha256']))
    p['historical']['inference_audit_sha256']=put_json(rs,ARCHIVE+'/inference_audit.json',dict(status='PASS',test_evaluated=False,training_performed=False,manifest_sha256=msha,missing=[],pending=[],verified=[0,1,2],receipts=recs))
    return repo,rs,p,labels,legacy


def test_historical_provenance(fake_history):
    result=audit_history(*fake_history)
    assert list(result)==['42','123','2026']
    assert all(x['legacy_identity_count']==12 and x['source_files']==5 for x in result.values())


def test_checkpoint_corruption(fake_history):
    repo,rs,p,labels,legacy=fake_history
    base=common.load(rs/RUNS/'baseline_audit.json')
    Path(base['parents']['42']['best']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='SHA256 mismatch'): audit_history(*fake_history)


def test_receipt_corruption(fake_history):
    repo,rs,p,labels,legacy=fake_history; ck=p['historical']['references']['42']['checkpoint_sha256']
    (rs/EVAL/'cache'/ck/'receipt.json').write_text('{}')
    with pytest.raises(ValueError,match='SHA256 mismatch'): audit_history(*fake_history)


def test_source_corruption(fake_history):
    repo,rs,p,labels,legacy=fake_history
    base=common.load(rs/RUNS/'baseline_audit.json')
    (Path(base['parents']['42']['run_directory'])/'source/models/example.py').write_text('changed')
    with pytest.raises(ValueError,match='SHA256 mismatch'): audit_history(*fake_history)


def test_cache_label_mismatch(fake_history):
    repo,rs,p,labels,legacy=fake_history; ck=p['historical']['references']['42']['checkpoint_sha256']; path=rs/EVAL/'cache'/ck/'predictions.npz'
    with np.load(path,allow_pickle=False) as f: data={k:f[k] for k in f.files}
    data['true_alpha'][0]=1; np.savez(path,**data)
    with pytest.raises(ValueError,match='Cache label mismatch'): verify_cache(path,labels,legacy,p)


def test_cache_nonfinite(fake_history):
    repo,rs,p,labels,legacy=fake_history; ck=p['historical']['references']['42']['checkpoint_sha256']; path=rs/EVAL/'cache'/ck/'predictions.npz'
    with np.load(path,allow_pickle=False) as f: data={k:f[k] for k in f.files}
    data['alpha_logits'][0,0]=np.nan; np.savez(path,**data)
    with pytest.raises(ValueError,match='Cache logits schema mismatch'): verify_cache(path,labels,legacy,p)


def test_live_plan_drift(fake_history):
    repo,rs,p,labels,legacy=fake_history; (repo/PLAN).write_text('{}')
    with pytest.raises(ValueError,match='SHA256 mismatch'): audit_history(*fake_history)
