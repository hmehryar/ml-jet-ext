"""Read-only recovery of historical selected-epoch metrics; no model loading."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

STUDIES = {'t04_06_v2_production': 80, 't04_07_loss_pilot': 80,
           't04_07_top4_production': 80, 't04_10_single_head': 200}
SEEDS = {42, 123, 2026}
SPLIT = 'b32725b5e4f3a8028cf1ac7082238d84356a304af0d9b044aec94a09ccf6df77'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def number(value):
    if value is None or value == '':
        return None
    v = float(value)
    if not math.isfinite(v):
        raise ValueError('nonfinite metric')
    return v


def dump(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in records for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys or ['empty'])
        w.writeheader(); w.writerows(records)


def cohort(study, name):
    if study == 't04_07_loss_pilot':
        return 'pilot_directory_production' if '-prod-' in name else 'pilot_directory_other'
    return study


def recover(run, study):
    single = study == 't04_10_single_head'
    cfgpath = run / 'config.resolved.json'
    manifestpath = run / 'run_manifest.json'
    cfg, manifest = load(cfgpath), load(manifestpath)
    task = cfg.get('task', 'joint')
    if cfg.get('model') not in ('clip', 'siglip') or task not in (('alpha_only','q0_only') if single else ('joint',)):
        raise ValueError('outside target model/task cohort')
    seed = int(cfg['seed'])
    if seed not in SEEDS:
        raise ValueError('unexpected seed')
    loss = cfg.get('moment_loss') or {}
    lp = run / 'loss_ablation_manifest.json'
    if single and lp.is_file():
        loss = load(lp).get('loss') or loss
    history = run / ('single_head_epoch_metrics.csv' if single else 'moment_epoch_metrics.csv')
    hist = rows(history)
    target = STUDIES[study]
    epochs = [int(r['epoch']) for r in hist]
    if epochs != list(range(1, target+1)):
        raise ValueError('incomplete or discontinuous root history')
    selector = 'val_macro_f1' if single else 'val_joint_accuracy'
    values = [number(r[selector]) for r in hist]
    if any(v is None or not 0 <= v <= 1 for v in values):
        raise ValueError('invalid selector')
    best = max(range(len(values)), key=values.__getitem__)
    epoch = best+1
    checkpoints = [p for p in run.rglob('best_epoch_*.pth') if re.fullmatch(r'best_epoch_0*'+str(epoch)+r'\.pth', p.name) and not any(x.startswith('_archive') for x in p.relative_to(run).parts)]
    if len(checkpoints) != 1:
        raise ValueError(f'selected checkpoint count={len(checkpoints)}')
    sessions = sorted((run/'sessions').glob('session-*/session_manifest.json'))
    # Session metadata filenames vary; require the canonical latest pointer and
    # check terminal status independently where a session manifest is present.
    latest = load(run/'latest_checkpoint.json')
    if latest.get('epoch') != target or not latest.get('path') or not (run/latest['path']).is_file():
        raise ValueError('invalid latest checkpoint pointer')
    if sessions and load(sessions[-1]).get('status') != 'completed':
        raise ValueError('terminal session not completed')
    if single:
        v = number(hist[-1].get('best_val_macro_f1'))
        if v is None or not math.isclose(v, values[best], abs_tol=1e-8):
            raise ValueError('running best mismatch')
    else:
        results = sorted((run/'sessions').glob('session-*/result.json'))
        if results:
            result = load(results[-1])
            if result.get('best_epoch') != epoch or not math.isclose(float(result['best_metric']), values[best], abs_tol=1e-8):
                raise ValueError('session selection mismatch')
    inputs = manifest.get('inputs', {})
    inputs = inputs.get('inputs' if single else 'input_records', {})
    val = inputs.get('val.csv' if single else 'val', {})
    split_hash = val.get('sha256') if isinstance(val, dict) else None
    if split_hash != SPLIT:
        raise ValueError('missing or mismatched validation split hash')
    common = dict(study=study, cohort=cohort(study,run.name),run_id=run.name,run_directory=str(run),model=cfg['model'],task=task,strategy=cfg.get('strategy'),moments=json.dumps(cfg['moments']),seed=seed,loss_spec=json.dumps(loss,sort_keys=True))
    selected = dict(common, selected_epoch=epoch, completed_epochs=target, selection_metric=selector, selection_value=values[best],checkpoint=str(checkpoints[0]),config_sha256=sha(cfgpath),history_sha256=sha(history),manifest_sha256=sha(manifestpath),history_path=str(history),validation_sha256=split_hash,session_status='completed' if sessions else 'not_verified')
    metrics = [{k:number(v) for k,v in r.items() if k.startswith(('train_','val_')) or k in ('lr','best_val_macro_f1')} for r in hist]
    for k,v in metrics[best].items():
        selected[k]=v
    for key in ('train_loss','val_loss',selector) + (('val_alpha_macro_f1','val_q0_macro_f1') if not single else ()):
        if selected.get(key) is None:
            raise ValueError('missing required selected metric: '+key)
    return selected, [dict(common,epoch=i+1,**m) for i,m in enumerate(metrics)]


def summarize(records):
    groups=defaultdict(list)
    keys=('study','cohort','model','task','strategy','moments','loss_spec')
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key, group in sorted(groups.items(),key=lambda x:str(x[0])):
        seeds=[r['seed'] for r in group]
        row=dict(zip(keys,key)); row.update(n_runs=len(group),seeds=';'.join(map(str,sorted(seeds))),complete_three_seed_group=len(seeds)==3 and set(seeds)==SEEDS)
        if len(seeds)!=len(set(seeds)):
            row['status']='duplicate_seed_no_aggregation'; out.append(row); continue
        row['status']='complete' if row['complete_three_seed_group'] else 'partial'
        fields=sorted({k for r in group for k in r if k.startswith(('train_','val_')) or k in ('selected_epoch','completed_epochs')})
        for k in fields:
            v=[r[k] for r in group if r.get(k) is not None]
            row[k+'_n']=len(v); row[k+'_mean']=statistics.mean(v) if v else None; row[k+'_sd']=statistics.stdev(v) if len(v)>1 else None
        out.append(row)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/t05_01/phase3b'))
    args=p.parse_args(); out=args.output.resolve(); allowed=Path('results/t05_01').resolve()
    if out.parent!=allowed or out.name!='phase3b' or out.exists():
        p.error('output must be a new results/t05_01/phase3b directory')
    if not args.training_root.is_dir(): p.error('training root missing')
    inventory=[]; all_records=[]; all_epochs=[]
    for study in STUDIES:
        base=args.training_root/study
        if not base.is_dir():
            inventory.append(dict(study=study,status='missing_study',reason=str(base))); continue
        for path in sorted(base.rglob('run_manifest.json')):
            run=path.parent
            item=dict(study=study,run_id=run.name,run_directory=str(run),cohort=cohort(study,run.name))
            if any(x.startswith('_archive') for x in run.relative_to(base).parts):
                item.update(status='excluded',reason='archived')
            else:
                try:
                    selected, epochs=recover(run,study)
                    all_records.append(selected); all_epochs.extend(epochs)
                    item.update(status='eligible',reason='')
                except (ValueError,KeyError,TypeError,OSError) as e:
                    item.update(status='excluded',reason=str(e))
            inventory.append(item)
    out.mkdir(parents=True)
    dump(out/'audit/run_eligibility.csv',inventory)
    dump(out/'historical/per_run_metrics.csv',all_records)
    dump(out/'historical/epoch_metrics.csv',all_epochs)
    summary=summarize(all_records); dump(out/'historical/summary.csv',summary)
    availability=[]; coverage={}
    for study in STUDIES:
        subset=[r for r in all_records if r['study']==study]
        coverage[study]={'eligible':len(subset),'discovered':sum(r['study']==study for r in inventory),'groups':sum(r['study']==study for r in summary)}
        for k in sorted({k for r in subset for k in r if k.startswith(('train_','val_'))} | {'val_joint_macro_f1'}):
            availability.append(dict(study=study,metric=k,available=sum(r.get(k) is not None for r in subset),eligible=len(subset)))
        dump(out/'historical'/study/'per_run_metrics.csv',subset)
        dump(out/'historical'/study/'summary.csv',[r for r in summary if r['study']==study])
    dump(out/'audit/metric_availability.csv',availability)
    report={'status':'REVIEW_REQUIRED','coverage':coverage,'eligible':len(all_records),'inventory_rows':len(inventory),'duplicate_seed_groups':sum(r['status']=='duplicate_seed_no_aggregation' for r in summary),'scope':'validation history only; cohort membership and historical reference regression pending','artifacts':[{'path':str(f.relative_to(out)),'sha256':sha(f)} for f in sorted(out.rglob('*.csv'))]}
    (out/'recovery_manifest.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({k:v for k,v in report.items() if k!='artifacts'},indent=2))


if __name__=='__main__': main()
