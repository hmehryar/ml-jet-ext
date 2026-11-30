"""CPU-only tests, synthetic files; never deserialize production checkpoints."""
import copy
import csv
import json
from pathlib import Path
import pytest
from tools.t05_02 import common as c
from tools.t05_02 import audit_baseline as a
from tools.t05_02 import prepare as p


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def j(path, content):
    return write(path,json.dumps(content))


def csvfile(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    return path


def test_approved_plan():
    plan=c.plan()
    assert len(p.matrix(plan))==6
    assert len({r[2] for r in p.matrix(plan)})==6
    assert plan['restart_rates']=={'backbone':2.5e-6,'adapter':2.5e-5,'heads':2.5e-5}
    assert plan['evaluation']==['val']
    assert p.policy_hash(80)==plan['parents']['42']['config']['training_protocol_hash']


@pytest.mark.parametrize('key,value',[('restart_fraction',.1),('evaluation',['test']),('milestones',[200]),('seeds',[42]),('arms',['exact'])])
def test_plan_tampering(tmp_path,monkeypatch,key,value):
    plan=c.plan(); plan[key]=value
    monkeypatch.setattr(c,'PLAN',j(tmp_path/'plan.json',plan))
    with pytest.raises(ValueError,match='plan changed'): c.plan()


@pytest.mark.parametrize('name',['../escape','/etc/passwd'])
def test_path_traversal(tmp_path,name):
    with pytest.raises(ValueError): c.inside(tmp_path,name)


def test_symlink(tmp_path):
    write(tmp_path/'target','a'); (tmp_path/'link').symlink_to(tmp_path/'target')
    with pytest.raises(ValueError): c.inside(tmp_path,'link')
    with pytest.raises(ValueError): c.tree(tmp_path)


def test_duplicate_json(tmp_path):
    with pytest.raises(ValueError): c.load(write(tmp_path/'bad.json','{"x":1,"x":2}'))


@pytest.mark.parametrize('mode,workers,cpus,valid',[('frozen_config',2,3,True),('cpu1_workers0_v1',0,1,True),('cpu1_workers0_v1',2,1,False),('frozen_config',0,2,False),('unknown',0,1,False),('cpu1_workers0_v1',0,2,False)])
def test_worker_profile(mode,workers,cpus,valid):
    doc=dict(configured_num_workers=2,effective_num_workers=workers,execution_profile=mode,slurm_cpus_per_task=cpus)
    if valid: assert a.profile(doc)==workers
    else:
        with pytest.raises(ValueError): a.profile(doc)


def test_history_tie():
    records=[dict(epoch=i,val_joint_accuracy=.2 if i in [40,50] else .1) for i in range(1,81)]
    a.history_check(records,40,.2)
    with pytest.raises(ValueError): a.history_check(records,50,.2)
    with pytest.raises(ValueError): a.history_check(records[:-1],40,.2)
    records[0]['val_joint_accuracy']='nan'
    with pytest.raises(ValueError): a.history_check(records,40,.2)


@pytest.fixture
def synthetic(tmp_path,monkeypatch):
    plan=c.plan(); repo=tmp_path/'repo'; dataset=tmp_path/'dataset'; out=tmp_path/'T04'; recs=[]; objs=[]; metrics=[]
    for split,n in [('train',11200),('val',1400)]:
        f=csvfile(dataset/'splits'/f'{split}.csv',[{'id':i} for i in range(n)])
        plan['split_hashes'][split]=c.sha(f)
    # Deliberately no test.csv.
    auditfile=write(tmp_path/'source_audit.json','historical audit fixture')
    plan['source_audit_sha256']=c.sha(auditfile)
    for seed in plan['seeds']:
        s=str(seed); pin=plan['parents'][s]; cfg=pin['config']; cfg.update(dataset_root=str(dataset),output_root=str(out),source_audit_report=str(auditfile))
        rid=f't04-07-clip-s4-e3-seed{s}-ce-physical-mae-lambda0p5-prod-v1'
        run=out/'clip/S4/E3'/f'seed-{s}'/rid
        config=j(run/'config.resolved.json',cfg); pin['config_sha256']=c.sha(config)
        for i in range(52): write(run/'source'/f'f{i}.py',f'# frozen {i}\n')
        hashes=c.tree(run/'source'); j(run/'source_manifest.json',hashes)
        mf=j(run/'run_manifest.json',dict(run_id=rid,configuration=cfg,configuration_sha256=pin['config_sha256'],git={'commit':plan['historical_commit']},test_set_evaluated=False,inputs={'global_cross_split_overlap':103221,'source_overlap_independence_claim':False,'input_records':{k:{'sha256':v} for k,v in plan['split_hashes'].items()}},source_hashes=hashes)); pin['manifest_sha256']=c.sha(mf)
        hist=csvfile(run/'moment_epoch_metrics.csv',[dict(epoch=i,val_joint_accuracy=.2 if i==pin['best_epoch'] else .1) for i in range(1,81)]); pin['history_sha256']=c.sha(hist)
        terminal=write(run/'sessions/session-001/checkpoints/epoch_000080.pth','fake terminal'); best=write(run/f"sessions/session-001/checkpoints/best_epoch_{pin['best_epoch']:06d}.pth",'fake best')
        pin.update(terminal_sha256=c.sha(terminal),best_sha256=c.sha(best))
        j(run/'latest_checkpoint.json',dict(epoch=80,path=str(terminal.relative_to(run)),sha256=pin['terminal_sha256'],session='session-001'))
        j(run/'sessions/session-001/session_manifest.json',dict(status='completed',mode='fresh',target_epochs=80,last_committed_epoch=80,last_checkpoint_sha256=pin['terminal_sha256'],run_manifest_sha256=pin['manifest_sha256'],config_sha256=pin['config_sha256']))
        j(run/'sessions/session-001/execution_profile.json',dict(configured_num_workers=2,effective_num_workers=0,execution_profile='cpu1_workers0_v1',slurm_cpus_per_task='1'))
        recs.append(dict(seed=s,role='clip_joint',run_id=rid,run_directory=str(run),config_sha256=pin['config_sha256'],checkpoint=str(best),checkpoint_sha256=pin['best_sha256'],checkpoint_best_epoch=pin['best_epoch'],split_sha256=plan['split_hashes']['val'],checkpoint_best_validation_metric=.2))
        objs.append(dict(seed=s,role='clip_joint',history_sha256=pin['history_sha256'],run_id=rid))
        metrics.append(dict(seed=s,system='CLIP joint',n=1400,joint_accuracy=.2))
    root=repo/'results/t05_01/phase3a'
    csvfile(root/'provenance/checkpoint_manifest.csv',recs); csvfile(root/'evaluation/val/original_objective_per_seed.csv',objs); csvfile(root/'evaluation/val/per_seed_metrics.csv',metrics)
    monkeypatch.setattr(a,'REPO',repo); monkeypatch.setattr(a,'plan',lambda:copy.deepcopy(plan))
    return plan,out,tmp_path


def test_full_audit_prepare(synthetic):
    plan,out,tmp=synthetic; before=c.tree(out)
    report=a.audit(); assert report['status']=='PASS'
    stage=tmp/'stage'; stage.mkdir()
    p.prepare_tree(stage,tmp/'final',report,plan,'fixture-commit')
    assert p.verify_prepared(stage)['children']==6
    assert c.tree(out)==before
    assert not list(stage.rglob('*.pth'))
    for row in c.load(stage/'_registry/runs.json'):
        child=stage/row['path']; cfg=c.load(child/'config.resolved.json'); policy=c.load(child/'continuation_policy.json')
        assert cfg['epochs']==200 and cfg['learning_rates']==plan['parents']['42']['config']['learning_rates']
        assert policy['restart_applied'] is False
        assert policy['restart_fraction']==(.25 if row['arm']=='restart25' else None)
    target=stage/'baseline_audit.json'; target.chmod(0o644); target.write_text('{}')
    with pytest.raises(ValueError,match='tree changed'): p.verify_prepared(stage)


@pytest.mark.parametrize('artifact',['terminal','history','source','config','pointer'])
def test_audit_rejects_tamper(synthetic,artifact):
    plan,out,tmp=synthetic
    run=next((out/'clip/S4/E3/seed-42').iterdir())
    files={'terminal':'sessions/session-001/checkpoints/epoch_000080.pth','history':'moment_epoch_metrics.csv','source':'source/f0.py','config':'config.resolved.json','pointer':'latest_checkpoint.json'}
    (run/files[artifact]).write_text('{}')
    with pytest.raises(ValueError): a.audit()


def test_prepare_readonly_source_snapshot(synthetic, monkeypatch):
    plan, out, tmp = synthetic
    report = a.audit()

    original_modes = {}

    for parent in report['parents'].values():
        source = Path(parent['run_directory']) / 'source'

        for file in source.rglob('*'):
            if file.is_file():
                file.chmod(0o444)
                original_modes[file] = file.stat().st_mode

        source.chmod(0o555)
        original_modes[source] = source.stat().st_mode

    before = c.tree(out)

    def reject_metadata_copy(*args, **kwargs):
        raise AssertionError(
            'Metadata-preserving copy must not be used'
        )

    monkeypatch.setattr(
        p.shutil,
        'copytree',
        reject_metadata_copy
    )

    monkeypatch.setattr(
        p.shutil,
        'copy2',
        reject_metadata_copy
    )

    stage = tmp / 'readonly-stage'
    stage.mkdir()

    try:
        p.prepare_tree(
            stage,
            tmp / 'readonly-final',
            report,
            plan,
            'fixture-readonly-commit'
        )

        assert p.verify_prepared(stage)['children'] == 6
        assert c.tree(out) == before

        for file, mode in original_modes.items():
            assert file.stat().st_mode == mode

        for row in c.load(stage / '_registry/runs.json'):
            child = stage / row['path']
            source = child / 'source'
            parent = report['parents'][str(row['seed'])]

            assert c.tree(source) == parent['source_hashes']
            assert source.stat().st_mode & 0o222 == 0

            for file in source.rglob('*'):
                assert file.stat().st_mode & 0o222 == 0

    finally:
        # Restore temporary fixture permissions for pytest cleanup.
        # These are synthetic test files, never real T04 artifacts.
        for parent in report['parents'].values():
            source = Path(parent['run_directory']) / 'source'
            source.chmod(0o755)

            for file in source.rglob('*'):
                file.chmod(0o755 if file.is_dir() else 0o644)
