"""Read-only audit of pinned T04 artifacts. No deserialization or test data access."""
import csv
import json
import math
import argparse
from pathlib import Path
from .common import REPO, plan, sha, load, require, inside, tree


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def check_hash(path, expected):
    require(sha(path) == expected, 'SHA-256 mismatch: ' + str(path))


def profile(doc):
    require(doc['configured_num_workers'] == 2, 'Configured workers changed')
    mode = doc['execution_profile']
    workers = doc['effective_num_workers']
    require(type(workers) is int, 'Invalid worker count')
    require((mode == 'frozen_config' and workers == 2) or
            (mode == 'cpu1_workers0_v1' and workers == 0 and str(doc['slurm_cpus_per_task']) == '1'), 'Unsupported historical profile')
    return workers


def history_check(history, best_epoch, best_metric):
    require([int(r['epoch']) for r in history] == list(range(1,81)), 'History not continuous')
    scores = [float(r['val_joint_accuracy']) for r in history]
    require(all(math.isfinite(x) and 0 <= x <= 1 for x in scores), 'Invalid historical score')
    require(scores.index(max(scores))+1 == best_epoch and max(scores) == best_metric, 'Historical selection mismatch')


def audit():
    p = plan()
    root = REPO / 'results/t05_01/phase3a'
    records = [r for r in rows(root/'provenance/checkpoint_manifest.csv') if r['role']=='clip_joint']
    objectives = [r for r in rows(root/'evaluation/val/original_objective_per_seed.csv') if r['role']=='clip_joint']
    baseline = [r for r in rows(root/'evaluation/val/per_seed_metrics.csv') if r['system'].strip().lower()=='clip joint']
    for rs in (records, objectives, baseline):
        require(sorted(int(r['seed']) for r in rs)==p['seeds'], 'Missing/duplicate baseline seed')
    dataset = Path(p['parents']['42']['config']['dataset_root'])
    for split, count in [('train',11200),('val',1400)]:
        path = inside(dataset/'splits',split+'.csv')
        check_hash(path,p['split_hashes'][split])
        with path.open(newline='') as f:
            require(sum(1 for _ in csv.DictReader(f))==count, 'Split count mismatch')
    result = {}
    for rec in records:
        s = rec['seed']; pin = p['parents'][s]; cfg = pin['config']
        runid = f't04-07-clip-s4-e3-seed{s}-ce-physical-mae-lambda0p5-prod-v1'
        run = Path(cfg['output_root'])/'clip/S4/E3'/f'seed-{s}'/runid
        require(rec['run_id']==runid and Path(rec['run_directory']).resolve()==run.resolve(), 'Wrong parent identity')
        config = inside(run,'config.resolved.json'); manifest = inside(run,'run_manifest.json')
        hist = inside(run,'moment_epoch_metrics.csv')
        for path,key in [(config,'config_sha256'),(manifest,'manifest_sha256'),(hist,'history_sha256')]:
            check_hash(path,pin[key])
        require(load(config)==cfg and rec['config_sha256']==pin['config_sha256'], 'Parent configuration mismatch')
        m = load(manifest)
        require(m['run_id']==runid and m['configuration']==cfg and m['configuration_sha256']==pin['config_sha256'], 'Manifest identity mismatch')
        require(m['git']['commit']==p['historical_commit'] and m['test_set_evaluated'] is False, 'Unexpected parent provenance')
        require(m['inputs']['global_cross_split_overlap']==p['source_overlap'] and m['inputs']['source_overlap_independence_claim'] is False, 'Source overlap disclosure mismatch')
        for split in ('train','val'):
            require(m['inputs']['input_records'][split]['sha256']==p['split_hashes'][split], 'Manifest split mismatch')
        check_hash(Path(cfg['source_audit_report']),p['source_audit_sha256'])
        require(tree(run/'source')==m['source_hashes'] and load(inside(run,'source_manifest.json'))==m['source_hashes'], 'Frozen source mismatch')
        require(len(m['source_hashes'])==52, 'Unexpected snapshot size')
        pointer = load(inside(run,'latest_checkpoint.json'))
        terminal_rel = 'sessions/session-001/checkpoints/epoch_000080.pth'
        best_rel = f"sessions/session-001/checkpoints/best_epoch_{pin['best_epoch']:06d}.pth"
        require(pointer.get('epoch')==80 and pointer.get('path')==terminal_rel and pointer.get('sha256')==pin['terminal_sha256'] and pointer.get('session')=='session-001', 'Terminal pointer mismatch')
        terminal = inside(run,terminal_rel); best = inside(run,best_rel)
        check_hash(terminal,pin['terminal_sha256']); check_hash(best,pin['best_sha256'])
        require(Path(rec['checkpoint']).resolve()==best.resolve() and rec['checkpoint_sha256']==pin['best_sha256'] and int(rec['checkpoint_best_epoch'])==pin['best_epoch'], 'Best checkpoint mismatch')
        require(rec['split_sha256']==p['split_hashes']['val'], 'Evaluation split mismatch')
        session_path=inside(run,'sessions/session-001/session_manifest.json')
        session=load(session_path)
        require(session['status']=='completed' and session['mode']=='fresh' and session['target_epochs']==session['last_committed_epoch']==80 and session['last_checkpoint_sha256']==pin['terminal_sha256'] and session['run_manifest_sha256']==pin['manifest_sha256'] and session['config_sha256']==pin['config_sha256'], 'Session mismatch')
        execution=inside(run,'sessions/session-001/execution_profile.json')
        effective=profile(load(execution))
        obj=next(r for r in objectives if r['seed']==s)
        metric=next(r for r in baseline if r['seed']==s)
        score=float(rec['checkpoint_best_validation_metric'])
        require(obj['history_sha256']==pin['history_sha256'] and obj['run_id']==runid and int(metric['n'])==1400 and float(metric['joint_accuracy'])==score, 'T05-01 reference mismatch')
        history_check(rows(hist),pin['best_epoch'],score)
        result[s]={'run_id':runid,'run_directory':str(run),'terminal':str(terminal),'best':str(best),'history':str(hist),'effective_workers':effective,'execution_profile_sha256':sha(execution),'session_manifest_sha256':sha(session_path),'pointer_sha256':sha(run/'latest_checkpoint.json'),'best_metric':score,'standardized_baseline':metric,'pins':pin,'source_hashes':m['source_hashes']}
    return {'status':'PASS','scope':'train/val metadata and historical bytes only','checkpoint_deserialization':'not performed in Stage 3A','source_overlap':p['source_overlap'],'parents':result}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(audit(),indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
