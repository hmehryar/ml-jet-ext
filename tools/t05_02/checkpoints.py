"""Append-only epoch journal. Atomic directory publication is the commit point.

A missing derived CSV is recoverable; journal records are never rewritten.
Call mutating functions under the run lock. No historical file is modified.
"""
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager
import torch
from . import common as c
from .bootstrap import validate_state

MILESTONES=(120,160,200)
# Recorded in the independent Stage 3A HPC acceptance output.
PREPARED_MANIFESTS={
 ('exact',42):'a011c8baaa9b0246fe2ec462ba0f594296036899bb0055d1ca6201b8610bc04c',
 ('exact',123):'5c98991e927d3769ad1d47ba16708d162282de3aafe0479bbfc6368e20cfa9d4',
 ('exact',2026):'299a99751f1612d44776cdee9a848c95f1cf908039c510bff3ea642c674c017f',
 ('restart25',42):'7753b0fe57616375f0ae43e18c2123dcb7dd4b318921917aa8f0de64d7179767',
 ('restart25',123):'9e959a93c5d5c9988a85d15fe15e7e75dc38a648476536a711cc5af7c25eb26c',
 ('restart25',2026):'70f68c38abe98679679d49bf154db40e4860e1bbe4521ec99ce2a53c5b71245e',
}


def sync_dir(path):
    fd=os.open(str(path),os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


@contextmanager
def lock(child):
    # Lock outside the prepared tree; Stage 3A evidence remains untouched.
    child=Path(child).resolve()
    root=child.parents[2]
    path=root.parent/('.t05_02_'+child.name+'.lock')
    fd=os.open(str(path),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())


def read_prefix(child):
    with (Path(child)/'history_prefix.csv').open(newline='') as f:
        reader=csv.DictReader(f); rows=list(reader); cols=reader.fieldnames
    c.require([int(r['epoch']) for r in rows]==list(range(1,81)),'Invalid history prefix')
    return cols,rows


def runtime(child): return Path(child)/'runtime-v1'


def immutable_check(root):
    """Verify all original Stage 3A files, allowing only child runtime additions."""
    from .prepare import matrix
    root=Path(root); record=c.load(root/'PREPARED.json'); p=c.plan()
    c.require(record['stage']=='3A' and record['commit']=='536ae53422fbcf1347873b10e492156cad3de54f' and record['execution_authorized'] is False,'Unexpected preparation revision')
    for rel,digest in record['files'].items():
        c.require(c.sha(c.inside(root,rel))==digest,'Prepared artifact changed: '+rel)
    registry=c.load(root/'_registry/runs.json')
    c.require([(r['arm'],r['seed'],r['run_id']) for r in registry]==matrix(p),'Registry mismatch')
    for r in registry:
        c.require(r['path']==str(Path(r['arm'])/f"seed-{r['seed']}"/r['run_id']),'Invalid child path')
        child=c.inside(root,r['path']); c.require(c.sha(child/'run_manifest.json')==r['manifest_sha256']==PREPARED_MANIFESTS[(r['arm'],r['seed'])],'Manifest identity')
        manifest=c.load(child/'run_manifest.json')
        for filename,key in [('config.resolved.json','configuration_sha256'),('parent_provenance.json','parent_provenance_sha256'),('continuation_policy.json','continuation_policy_sha256'),('history_prefix.csv','history_prefix_sha256'),('moment_epoch_metrics.csv','history_prefix_sha256')]:
            c.require(c.sha(child/filename)==manifest[key],'Child immutable file mismatch: '+filename)
        c.require(c.tree(child/'source')==manifest['source_hashes'],'Child frozen source mismatch')
        c.require(c.load(child/'parent_provenance.json')['pins']==p['parents'][str(r['seed'])],'Parent pin mismatch')
        c.require(not (child/'latest_checkpoint.json').exists() and not list((child/'sessions').iterdir()),'Unexpected legacy runtime state')
        c.require(not runtime(child).is_symlink(),'Unsafe runtime path')
    return registry


def journal(child, *, production=True, verify_bytes=True):
    child=Path(child); base=runtime(child); c.require(base.is_dir() and not base.is_symlink(),'Unsafe runtime directory'); cols,prefix=read_prefix(child)
    manifest=c.sha(child/'run_manifest.json'); config=c.sha(child/'config.resolved.json')
    prov=c.load(child/'parent_provenance.json'); policy=c.load(child/'continuation_policy.json'); arm=policy['arm']
    entries=sorted(base.glob('epoch_*'))
    c.require(entries and [d.name for d in entries]==[f'epoch_{e:06d}' for e in range(80,80+len(entries))] and len(entries)<=121,'Journal gap or invalid epoch')
    records=[]; prev=None; best={'kind':'parent','path':prov['best'],'sha256':prov['pins']['best_sha256'],'epoch':prov['pins']['best_epoch'],'metric':prov['best_metric']}; extension=None
    protected={80}
    for i,d in enumerate(entries):
        c.require(d.is_dir() and not d.is_symlink(),'Unsafe epoch directory')
        r=c.load(c.inside(d,'commit.json')); e=80+i
        c.require(r['epoch']==e and r['previous_sha256']==prev and r['manifest_sha256']==manifest and r['config_sha256']==config and r['arm']==arm,'Journal identity/chain mismatch')
        c.require(r['restart_applied']==(arm=='restart25'),'Restart invariant')
        row=r['row']; c.require(set(row)==set(cols) and int(row['epoch'])==e,'Metric row schema')
        c.require(all(v=='' or math.isfinite(float(v)) for v in row.values()),'Nonfinite metric row')
        if e==80:
            c.require(row==prefix[-1] and r['parent_sha256']==prov['pins']['terminal_sha256'],'Bootstrap lineage mismatch')
        else:
            score=float(row['val_joint_accuracy']); c.require(0<=score<=1,'Invalid validation score')
            ref={'kind':'child','path':f'epoch_{e:06d}/checkpoint.pth','sha256':r['checkpoint_sha256'],'epoch':e,'metric':score}
            if score>best['metric']: best=ref
            if extension is None or score>extension['metric']: extension=ref
        c.require(r['best']==best and r['extension_best']==extension,'Selection journal mismatch')
        if e in MILESTONES:
            protected.add(e)
            for ref in (best,extension):
                if ref and ref['kind']=='child': protected.add(ref['epoch'])
        prev=c.sha(d/'commit.json'); records.append(r)
    last=records[-1]; protected.add(last['epoch'])
    for ref in (best,extension):
        if ref and ref['kind']=='child': protected.add(ref['epoch'])
    for e in protected:
        d=entries[e-80]; path=c.inside(d,'checkpoint.pth'); c.require(path.is_file(),'Retained checkpoint missing')
        if verify_bytes: c.require(c.sha(path)==records[e-80]['checkpoint_sha256'],'Retained checkpoint checksum mismatch')
    if verify_bytes: c.require(c.sha(Path(prov['best']))==prov['pins']['best_sha256'],'Historical incumbent changed')
    return records,protected


def recover(child, *, production=True, prune=False, verify_bytes=True):
    """Rebuild derived history atomically; reject divergence, allow missing suffix."""
    child=Path(child); base=runtime(child); records,protected=journal(child,production=production,verify_bytes=verify_bytes)
    cols,rows=read_prefix(child); rows.extend(r['row'] for r in records[1:]); dest=base/'moment_epoch_metrics.csv'
    if dest.exists():
        with dest.open(newline='') as f:
            reader=csv.DictReader(f); actual=list(reader)
            c.require(reader.fieldnames==cols and actual==rows[:len(actual)],'Derived history diverges from journal')
    fd,tmp=tempfile.mkstemp(prefix='.history-',dir=base)
    try:
        with os.fdopen(fd,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,dest); sync_dir(base)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    if prune:
        for r in records:
            if r['epoch'] not in protected:
                path=c.inside(base,f"epoch_{r['epoch']:06d}/checkpoint.pth")
                if path.exists(): path.unlink(); sync_dir(path.parent)
    return records[-1]


def commit(child,state,telemetry,*,production=True):
    """Publish one new epoch. Caller owns lock. Crash before rename leaves orphan only."""
    child=Path(child); base=runtime(child); epoch=state['epoch']; policy=c.load(child/'continuation_policy.json'); arm=policy['arm']
    validate_state(state,epoch,production=production,arm=arm)
    mh=c.sha(child/'run_manifest.json'); ch=c.sha(child/'config.resolved.json')
    c.require(state['manifest_sha256']==mh and state['config_sha256']==ch,'Child checkpoint identity mismatch')
    prov=c.load(child/'parent_provenance.json'); cols,prefix=read_prefix(child)
    c.require(state['metrics_columns']==cols,'History schema changed')
    row={k:str(state['metrics_row'][k]) for k in cols}
    c.require(set(state['metrics_row'])==set(cols) and all(v=='' or math.isfinite(float(v)) for v in row.values()),'Invalid metric row')
    if epoch==80:
        c.require(not list(base.glob('epoch_*')) and row==prefix[-1],'Bootstrap already committed or row changed')
        prev=None; best={'kind':'parent','path':prov['best'],'sha256':prov['pins']['best_sha256'],'epoch':prov['pins']['best_epoch'],'metric':prov['best_metric']}; ext=None
    else:
        records,_=journal(child,production=production,verify_bytes=False); last=records[-1]
        c.require(epoch==last['epoch']+1 and epoch<=200,'Nonconsecutive epoch')
        prev=c.sha(base/f"epoch_{last['epoch']:06d}"/'commit.json'); best=last['best']; ext=last['extension_best']
    stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=base)); dest=base/f'epoch_{epoch:06d}'
    with (stage/'checkpoint.pth').open('xb') as f:
        torch.save(state,f); f.flush(); os.fsync(f.fileno())
    digest=c.sha(stage/'checkpoint.pth')
    if epoch>80:
        ref={'kind':'child','path':f'epoch_{epoch:06d}/checkpoint.pth','sha256':digest,'epoch':epoch,'metric':float(row['val_joint_accuracy'])}
        if ref['metric']>best['metric']: best=ref
        if ext is None or ref['metric']>ext['metric']: ext=ref
    c.require(state['best_epoch']==best['epoch'] and state['best_metric']==best['metric'],'Checkpoint selection mismatch')
    record=dict(epoch=epoch,previous_sha256=prev,manifest_sha256=mh,config_sha256=ch,arm=arm,restart_applied=arm=='restart25',parent_sha256=prov['pins']['terminal_sha256'],checkpoint_sha256=digest,row=row,best=best,extension_best=ext,telemetry=telemetry)
    write_json(stage/'commit.json',record); sync_dir(stage)
    c.require(not dest.exists(),'Epoch destination exists'); os.rename(stage,dest); sync_dir(base)
    return recover(child,production=production,prune=True,verify_bytes=False)


def load_latest(child, *, production=True, readonly=False):
    last=journal(child,production=production)[0][-1] if readonly else recover(child,production=production,prune=True); base=runtime(child)
    path=base/f"epoch_{last['epoch']:06d}"/'checkpoint.pth'
    s=torch.load(path,map_location='cpu',weights_only=False)
    validate_state(s,last['epoch'],production=production,arm=last['arm'])
    c.require(s['manifest_sha256']==last['manifest_sha256'] and s['config_sha256']==last['config_sha256'] and s['best_epoch']==last['best']['epoch'] and s['best_metric']==last['best']['metric'] and {k:str(v) for k,v in s['metrics_row'].items()}==last['row'],'Checkpoint/journal mismatch')
    return s
