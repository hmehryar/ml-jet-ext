"""Prepare six isolated child directories; no checkpoint loading or training."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from . import common as c
from .audit_baseline import audit


def policy_hash(epochs):
    # Matches TrainingPolicy.canonical at the verified T04 base revision.
    value = dict(epochs=epochs, protocol_id='fixed_budget_v2',
                 early_stopping_enabled=False, validation_every_epochs=1,
                 best_checkpoint_enabled=True, lr_scheduler_enabled=True)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def matrix(plan):
    return [(arm,seed,f't05-02-clip-joint-{arm}-seed{seed}-v1')
            for arm in plan['arms'] for seed in plan['seeds']]


def child_config(parent, root):
    cfg=copy.deepcopy(parent)
    cfg.update(epochs=200, training_protocol_hash=policy_hash(200), output_root=str(root))
    return cfg


def prepare_tree(stage, final, report, plan, commit):
    """Write only to private staging area. No checkpoint files are copied."""
    stage, final = Path(stage), Path(final)
    protocol=stage/'_protocols'/'stage3a-v1'
    protocol.mkdir(parents=True)
    shutil.copyfile(c.PLAN,protocol/'continuation_plan.json')
    src=protocol/'source'; src.mkdir()
    for f in sorted(Path(__file__).parent.glob('*.py')):
        require_name=f.name
        shutil.copyfile(f,src/require_name)
    c.dump(protocol/'protocol_manifest.json',{'schema':1,'stage':'3A','commit':commit,'plan_sha256':c.sha(protocol/'continuation_plan.json'),'source_hashes':c.tree(src),'execution_authorized':False})
    c.dump(stage/'baseline_audit.json',report)
    registry=[]
    for arm,seed,runid in matrix(plan):
        parent=report['parents'][str(seed)]
        rel=Path(arm)/f'seed-{seed}'/runid
        child=stage/rel; child.mkdir(parents=True)
        cfg=child_config(parent['pins']['config'],final)
        c.dump(child/'config.resolved.json',cfg)
        c.dump(child/'parent_provenance.json',parent)
        shutil.copyfile(parent['history'],child/'history_prefix.csv')
        shutil.copyfile(parent['history'],child/'moment_epoch_metrics.csv')
        c.require(c.sha(child/'history_prefix.csv')==c.sha(child/'moment_epoch_metrics.csv')==parent['pins']['history_sha256'],'History copy mismatch')
        # Copy verified source bytes without inheriting read-only filesystem
        # metadata. Freeze the completed child snapshot after verification.
        source_root = Path(parent['run_directory']) / 'source'
        destination = child / 'source'
        destination.mkdir()

        for relative in sorted(parent['source_hashes']):
            source_file = c.inside(source_root, relative)
            target_file = c.inside(destination, relative)

            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target_file)

            c.require(
                c.sha(target_file) == parent['source_hashes'][relative],
                f'Source file copy mismatch: {relative}'
            )
        c.require(c.tree(child/'source')==parent['source_hashes'],'Source copy mismatch')
        c.dump(child/'source_manifest.json',parent['source_hashes'])
        c.dump(child/'continuation_policy.json',{'schema':1,'arm':arm,'parent_epoch':80,'milestones':plan['milestones'],'evaluation':['val'],'effective_workers':parent['effective_workers'],'restart_fraction':plan['restart_fraction'] if arm=='restart25' else None,'restart_rates':plan['restart_rates'] if arm=='restart25' else None,'restart_at_epoch':81 if arm=='restart25' else None,'scheduler_reset':arm=='restart25','restart_applied':False,'selection':'val_joint_accuracy','tie_break':'earliest','scheduler_restart_settings':{'mode':'min','monitor':'val_loss','factor':.5,'patience':4,'threshold':1e-4,'threshold_mode':'rel','min_lr':1e-8,'eps':1e-8,'cooldown':0} if arm=='restart25' else None})
        c.dump(child/'run_manifest.json',{'schema':1,'stage':'3A','state':'PREPARED_NOT_BOOTSTRAPPED','run_id':runid,'seed':seed,'arm':arm,'source_commit':commit,'source_hashes':parent['source_hashes'],'configuration_sha256':c.sha(child/'config.resolved.json'),'parent_provenance_sha256':c.sha(child/'parent_provenance.json'),'continuation_policy_sha256':c.sha(child/'continuation_policy.json'),'history_prefix_sha256':parent['pins']['history_sha256'],'protocol_manifest_sha256':c.sha(protocol/'protocol_manifest.json'),'evaluation':['val'],'test_set_evaluated':False,'execution_authorized':False})
        (child/'sessions').mkdir()
        registry.append({'run_id':runid,'arm':arm,'seed':seed,'path':str(rel),'state':'PREPARED_NOT_BOOTSTRAPPED','manifest_sha256':c.sha(child/'run_manifest.json')})
    (stage/'_registry').mkdir()
    c.dump(stage/'_registry'/'runs.json',registry)
    c.dump(stage/'PREPARED.json',{'schema':1,'stage':'3A','commit':commit,'files':c.tree(stage),'execution_authorized':False})
    # Protect immutable evidence; later stages may append only to child histories/sessions.
    for path in stage.rglob('*'):
        if path.is_file() and path.name!='moment_epoch_metrics.csv':
            path.chmod(0o444)
    for path in stage.rglob('source'):
        if path.is_dir():
            for sub in path.rglob('*'):
                if sub.is_dir(): sub.chmod(0o555)
            path.chmod(0o555)


def verify_prepared(root):
    root=Path(root)
    record=c.load(root/'PREPARED.json')
    c.require(record['stage']=='3A' and record['execution_authorized'] is False,'Not Stage 3A')
    actual=c.tree(root); actual.pop('PREPARED.json',None)
    c.require(actual==record['files'],'Prepared tree changed')
    p=c.plan(); registry=c.load(root/'_registry/runs.json')
    c.require([(r['arm'],r['seed'],r['run_id']) for r in registry]==matrix(p),'Registry mismatch')
    for r in registry:
        expected=Path(r['arm'])/f"seed-{r['seed']}"/r['run_id']
        c.require(Path(r['path'])==expected,'Invalid child location')
        child=c.inside(root,r['path'])
        c.require(c.sha(child/'run_manifest.json')==r['manifest_sha256'],'Manifest mismatch')
        c.require(not (child/'latest_checkpoint.json').exists() and not list((child/'sessions').iterdir()),'Unexpected runtime state')
    return {'status':'PASS','children':len(registry),'execution_authorized':False}


def apply():
    commit=c.git_guard(); p=c.plan(); report=audit()
    root=c.ROOT
    # Research storage mount may itself be a symlink; forbid symlinks below T05 parent.
    root.parent.mkdir(parents=True,exist_ok=True)
    c.require(not root.parent.is_symlink(),'Unsafe T05 parent')
    lock=root.parent/'.t05_02_stage3a.lock'
    fd=os.open(str(lock),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        c.require(not root.exists() and not root.is_symlink(),'Destination exists; verify or review, never overwrite')
        stage=Path(tempfile.mkdtemp(prefix='.t05_02_stage3a-',dir=root.parent))
        try:
            prepare_tree(stage,root,report,p,commit)
            verify_prepared(stage)
            c.require(c.git_guard()==commit,'Repository changed during preparation')
            c.require(not root.exists() and not root.is_symlink(),'Destination appeared')
            os.rename(stage,root)
        except BaseException:
            # Preserve private staging for forensic review, not a published run.
            print('Unpublished staging retained:',stage,flush=True)
            raise
    return verify_prepared(root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preview',action='store_true')
    group.add_argument('--apply',action='store_true')
    group.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.preview:
        report=audit()
        result={'status':'PREVIEW_ONLY','root':str(c.ROOT),'matrix':matrix(c.plan()),'workers':{s:r['effective_workers'] for s,r in report['parents'].items()},'execution_authorized':False}
    elif args.apply: result=apply()
    else: result=verify_prepared(c.ROOT)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=='__main__': main()
