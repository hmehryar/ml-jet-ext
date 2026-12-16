"""Read-only historical and dataset provenance audit. Never deserializes checkpoints."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from .common import (REPO, require, protocol, checked_file, inside, sha, digest,
                     load, git, mapping, PROTOCOL_SHA256)
from .dataset import audit_dataset

T05 = 'training_output/T05/'
RUNS = T05 + 't05_02_extended_joint'
EVAL = T05 + 't05_02_extended_joint_evaluation_v1'
ARCHIVE = T05 + 't05_02_extended_joint_results/final_v1/provenance'
PLAN = 'config/t05_02/continuation_plan.json'
INITIALIZERS = {'data/__init__.py', 'models/__init__.py', 'train_utils/__init__.py'}


def verify_cache(path, labels, expected_legacy, p):
    # Only identities and labels are interpreted; logits are checked for schema
    # and finiteness, never ranked, masked, scored or evaluated.
    n = len(labels)
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {'sample_ids', 'true_alpha', 'true_q0', 'alpha_logits', 'q0_logits'},
                'Unexpected cache schema')
        ids, a, q = (data[k] for k in ('sample_ids', 'true_alpha', 'true_q0'))
        require(ids.shape == a.shape == q.shape == (n,) and ids.dtype.kind == 'U'
                and a.dtype == q.dtype == np.dtype('int64'), 'Cache label schema mismatch')
        require(len(set(ids.tolist())) == n and set(ids.tolist()) == set(labels), 'Cache identity mismatch')
        require(all(labels[i] == (int(x), int(y)) for i, x, y in zip(ids, a, q)), 'Cache label mismatch')
        for key, h in (('alpha_logits', 'alpha'), ('q0_logits', 'q0')):
            z = data[key]
            require(z.shape == (n, len(p['full'][h])) and z.dtype == np.dtype('float32')
                    and np.isfinite(z).all(), 'Cache logits schema mismatch')
        m = mapping(p)
        retained = {i for i,x,y in zip(ids,a,q) if x in m['alpha_legacy_to_full'] and y in m['q0_legacy_to_full']}
        require(retained == expected_legacy, 'Cache legacy identity mismatch')
        return ids.tolist()


def audit_history(repo, root, p, labels, legacy_ids):
    hist = p['historical']; seeds = p['training']['seeds']
    plan_raw = git(repo, 'show', f"{p['base_commit']}:{PLAN}")
    require(digest(plan_raw) == hist['plan_sha256'], 'Base Git plan mismatch')
    require(checked_file(repo, PLAN, hist['plan_sha256']).read_bytes() == plan_raw, 'Live plan drift')
    plan = json.loads(plan_raw)
    require(plan['seeds'] == seeds and plan['evaluation'] == ['val'] and
            plan['historical_commit'] == p['historical_commit'] and
            all(plan['split_hashes'][s] == p['split_hashes'][s] for s in ('train','val')),
            'Historical plan scope mismatch')
    base = load(checked_file(root, RUNS+'/baseline_audit.json', hist['baseline_sha256']))
    require(base['status'] == 'PASS' and set(base['parents']) == set(map(str,seeds)), 'Baseline not accepted')
    manifest_path = checked_file(root, EVAL+'/evaluation_manifest.json', hist['evaluation_manifest_sha256'])
    archive = checked_file(root, ARCHIVE+'/evaluation_manifest.json', hist['evaluation_manifest_sha256'])
    require(manifest_path.read_bytes() == archive.read_bytes(), 'Manifest archive mismatch')
    manifest = load(manifest_path)
    require(manifest['split'] == 'val' and manifest['split_sha256'] == p['split_hashes']['val']
            and manifest['class_values'] == p['full'], 'Evaluation manifest mismatch')
    audit = load(checked_file(root, ARCHIVE+'/inference_audit.json', hist['inference_audit_sha256']))
    require(audit['status'] == 'PASS' and audit['test_evaluated'] is False and audit['training_performed'] is False
            and audit['manifest_sha256'] == hist['evaluation_manifest_sha256']
            and not audit['missing'] and not audit['pending'], 'Inference audit mismatch')
    receipts = {r['checkpoint_sha256']: r for r in audit['receipts']}
    result = {}; reference_ids = None; reference_sources = None
    for seed in seeds:
        k = str(seed); ref = hist['references'][k]; pin = plan['parents'][k]; parent = base['parents'][k]
        require(parent['pins'] == pin and pin['best_sha256'] == ref['checkpoint_sha256']
                and pin['best_epoch'] == ref['best_epoch'], 'Parent pin mismatch')
        runid = f't04-07-clip-s4-e3-seed{seed}-ce-physical-mae-lambda0p5-prod-v1'
        run_rel = f'training_output/T04/t04_07_loss_pilot/clip/S4/E3/seed-{seed}/{runid}'
        run = inside(root, run_rel)
        require(parent['run_id'] == runid and Path(parent['run_directory']).resolve() == run.resolve(), 'Historical run identity mismatch')
        refs = {'best': (f"sessions/session-001/checkpoints/best_epoch_{ref['best_epoch']:06d}.pth", 'best_sha256'),
                'terminal': ('sessions/session-001/checkpoints/epoch_000080.pth', 'terminal_sha256'),
                'history': ('moment_epoch_metrics.csv', 'history_sha256')}
        for name,(rel, key) in refs.items():
            file = checked_file(run, rel, pin[key])
            require(Path(parent[name]).resolve() == file.resolve(), 'Historical artifact identity mismatch')
        cfg = load(checked_file(run, 'config.resolved.json', pin['config_sha256']))
        checked_file(run, 'run_manifest.json', pin['manifest_sha256'])
        require(cfg == pin['config'] and cfg['seed'] == seed and parent['effective_workers'] == p['training']['effective_workers'], 'Resolved config mismatch')
        for key in ('model','strategy','moments','checkpoint','checkpoint_revision','epochs','batch_size',
                    'gradient_accumulation','precision','optimizer','learning_rates','scheduler','training_protocol'):
            require(cfg[key] == p['training'][key], f'Historical configuration mismatch: {key}')
        require(cfg['moment_loss'] == {'type':'ce_physical_mae','mae_weight':.5}, 'Historical loss mismatch')
        with (run/'moment_epoch_metrics.csv').open(newline='', encoding='utf-8') as f:
            history = list(csv.DictReader(f))
        scores = [float(r['val_joint_accuracy']) for r in history]
        require([int(r['epoch']) for r in history] == list(range(1,81)) and all(math.isfinite(v) for v in scores), 'Invalid historical history')
        require(scores.index(max(scores))+1 == ref['best_epoch'] and max(scores) == float(parent['best_metric'])
                and abs(max(scores)-ref['joint_correct']/len(labels)) < 1e-12, 'Historical selection mismatch')
        hashes = parent['source_hashes']
        require(len(hashes) == hist['sources_per_run'] and INITIALIZERS | {'config.original.yml'} <= set(hashes), 'Source inventory mismatch')
        implementation = {rel: h for rel,h in hashes.items() if rel != 'config.original.yml'}
        if reference_sources is None: reference_sources = implementation
        require(reference_sources == implementation, 'Cross-seed source drift')
        source = inside(run, 'source')
        for rel, h in sorted(hashes.items()):
            checked_file(source, rel, h)
            if rel in INITIALIZERS:
                require(h == digest(b''), 'Nonempty generated initializer')
            elif rel != 'config.original.yml':
                require(digest(git(repo, 'show', f"{p['historical_commit']}:{rel}")) == h, 'Historical source/Git mismatch')
        selected = [r for r in manifest['references'] if r['arm']=='historical' and int(r['seed'])==seed
                    and int(r['budget'])==80 and r['kind']=='cumulative_best']
        ck = ref['checkpoint_sha256']; ix = ref['cache_index']; rr = receipts[ck]
        require(len(selected)==1 and selected[0]['checkpoint_sha256']==ck and int(selected[0]['epoch'])==ref['best_epoch']
                and ix in audit['verified'] and manifest['checkpoints'][ix]['checkpoint_sha256']==ck
                and int(rr['index'])==ix and rr['predictions_sha256']==ref['predictions_sha256']
                and rr['receipt_sha256']==ref['receipt_sha256'], 'Historical cache selection mismatch')
        cache = inside(root, EVAL+'/cache/'+ck)
        pred = checked_file(cache, 'predictions.npz', ref['predictions_sha256'])
        receipt = load(checked_file(cache, 'receipt.json', ref['receipt_sha256']))
        require(receipt['status']=='PASS' and receipt['split']=='val' and receipt['checkpoint_sha256']==ck
                and receipt['manifest_sha256']==hist['evaluation_manifest_sha256']
                and receipt['predictions_sha256']==ref['predictions_sha256']
                and receipt['training_performed'] is False and receipt['test_evaluated'] is False, 'Cache receipt mismatch')
        ids = verify_cache(pred, labels, legacy_ids, p)
        if reference_ids is None: reference_ids=ids
        require(ids==reference_ids, 'Cross-seed cache order mismatch')
        result[k] = {'run_id':runid, 'best_epoch':ref['best_epoch'], 'best_sha256':ck,
                     'terminal_sha256':pin['terminal_sha256'], 'config_sha256':pin['config_sha256'],
                     'history_sha256':pin['history_sha256'], 'manifest_sha256':pin['manifest_sha256'],
                     'source_files':len(hashes), 'git_source_files':len(hashes)-4,
                     'prediction_sha256':ref['predictions_sha256'], 'receipt_sha256':ref['receipt_sha256'],
                     'validation_identity_count':len(ids), 'legacy_identity_count':len(legacy_ids)}
    return result


def audit_all(repo=REPO):
    p = protocol(repo); root = Path(p['rs_root']).resolve(strict=True)
    data = inside(root, p['dataset_rel'])
    ds, labels, legacy, overlap, samples, hashes = audit_dataset(data, p)
    history = audit_history(repo, root, p, labels['val'], legacy['val'])
    report = {'status':'PASS','protocol_sha256':PROTOCOL_SHA256,'base_commit':p['base_commit'],
              'historical_commit':p['historical_commit'],'original_split_sha256':p['split_hashes'],
              'historical':history,'dataset':ds,'scope':'train_val_metadata_and_historical_artifact_bytes',
              'checkpoint_deserialization':False,'restricted_inference_performed':False,
              'production_training_performed':False,'held_out_accessed':False}
    return p, root, data, report, overlap, samples, hashes


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__); parser.parse_args()
    _,_,_,report,_,_,_=audit_all()
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == '__main__': main()
