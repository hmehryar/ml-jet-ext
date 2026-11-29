"""Validation-only additive evaluator. Run from repository root."""
import argparse, csv, json, tempfile, shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from .metrics import joint,head,ALPHA,Q0,require
from .audit_provenance import audit,verify_artifacts,read_csv,indexed,SEEDS,SYSTEMS,sha,SPLIT_HASH
from .recover_selected_losses import recover

def write_csv(path,rows):
    require(bool(rows),f'Empty output {path}')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def write_json(path,obj): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def summarize(rows,keys,fields=None):
    groups=defaultdict(list)
    for row in rows: groups[tuple(row[k] for k in keys)].append(row)
    result=[]
    for group,subset in groups.items():
        require(len({r['seed'] for r in subset})==len(subset),'Duplicate seed in summary')
        out=dict(zip(keys,group));out['seeds']=';'.join(str(s) for s in sorted(r['seed'] for r in subset));out['n_seeds']=len(subset)
        names=fields or list(dict.fromkeys(k for r in subset for k,v in r.items() if k not in (*keys,'seed') and isinstance(v,(float,int))))
        for k in names:
            vals=[float(r[k]) for r in subset if r.get(k) is not None]
            out[k+'_mean']=float(np.mean(vals)) if vals else None
            out[k+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
            out[k+'_n']=len(vals)
        result.append(out)
    return result

def paired(rows):
    ref={r['seed']:r for r in rows if r['system']=='CLIP joint'}
    return [dict(system=r['system'],reference='CLIP joint',seed=r['seed'],**{k:r[k]-ref[r['seed']][k] for k in r if k not in ('system','seed','n')}) for r in rows if r['system']!='CLIP joint']

def compare(root,rows,summary,samples,pooled):
    old=root/'evaluation/val'; counts=defaultdict(int); maximum=defaultdict(float)
    def compare_rows(filename,new,keys,category):
        prior=indexed(read_csv(old/filename),keys); current=indexed(new,keys)
        require(set(prior)==set(current),f'{filename} key mismatch')
        for key,r in prior.items():
            for k,v in r.items():
                if k in keys: continue
                require(k in current[key],f'Missing regression field {k}')
                actual=current[key][k]
                try: delta=abs(float(v)-float(actual))
                except (ValueError,TypeError): delta=0. if str(actual)==v else float('inf')
                require(np.isfinite(delta) and delta<=1e-10,f'{filename} {key} {k}: {actual} != {v}')
                counts[category]+=1;maximum[category]=max(maximum[category],delta)
        return len(prior)
    require(compare_rows('per_seed_metrics.csv',rows,('system','seed'),'per_seed')==18 and counts['per_seed']==522,'Historical metric coverage')
    require(compare_rows('summary_mean_sd.csv',summary,('system',),'summary')==6,'Historical summary coverage')
    require(compare_rows('per_sample_predictions.csv',samples,('system','seed','sample_id'),'sample_fields')==25200,'Historical sample coverage')
    for (name,task),cm in pooled.items():
        safe=name.replace(' ','_').replace('α','alpha').replace('+','plus')
        expected=np.load(old/f'{safe}_{task}_confusion.npy',allow_pickle=False)
        require(np.array_equal(cm,expected),f'Confusion mismatch {name} {task}');counts['confusion_matrices']+=1
    require(counts['confusion_matrices']==18,'Confusion coverage')
    return dict(status='PASS',comparisons=dict(counts),max_absolute_difference=dict(maximum),tolerance=1e-10,failures=0)

def evaluate(root,split_csv,output,full=False):
    root=Path(root);output=Path(output);split_csv=Path(split_csv)
    allowed=Path('results/t05_01').resolve(); target=output.resolve()
    require(target.is_relative_to(allowed) and not target.is_relative_to(root.resolve()),'Output must be under results/t05_01')
    require(not output.exists(),'Output already exists; choose a new output directory')
    before=verify_artifacts(root); caches,records=audit(root,split_csv,full)
    losses=[recover(r) for r in records]
    rows=[]; specialists=[]; perclass=[]; samples=[]; pooled={}
    def add_classes(name,seed,task,classes,kind):
        for c in classes:
            i=c['class_index']; label=f'{ALPHA[i//5]:.2f}/{Q0[i%5]:.1f}' if task=='joint' else str((ALPHA if task=='alpha' else Q0)[i])
            perclass.append(dict(system=name,seed=seed,task=task,kind=kind,class_label=label,**c))
    for s in SEEDS:
        for name,(ar,qr) in SYSTEMS.items():
            a=caches[s,ar];q=caches[s,qr];ya=a['true_alpha'];yq=a['true_q0'];ids=a['sample_ids']
            m,classes,cms,pa,pq=joint(ya,yq,a['alpha_logits'],q['q0_logits']);rows.append(dict(system=name,seed=s,n=len(ids),**m))
            for task in classes:
                add_classes(name,s,task,classes[task],'joint_system');key=(name,task);pooled[key]=pooled.get(key,0)+cms[task]
            for i,sid in enumerate(ids):
                ac=int(pa[i]==ya[i]);qc=int(pq[i]==yq[i]);samples.append(dict(system=name,seed=s,sample_id=str(sid),true_alpha=int(ya[i]),true_q0=int(yq[i]),pred_alpha=int(pa[i]),pred_q0=int(pq[i]),alpha_correct=ac,q0_correct=qc,joint_correct=ac*qc))
        for role in ('clip_alpha','clip_q0','siglip_alpha','siglip_q0'):
            task=role.split('_')[1];d=caches[s,role];m,classes,cm,p=head(d['true_'+task],d[task+'_logits'],ALPHA if task=='alpha' else Q0)
            specialists.append(dict(system=role,task=task,seed=s,n=len(p),**m));add_classes(role,s,task,classes,'specialist')
    summary=summarize(rows,('system',));
    for r in summary:r['n_per_seed']=1400
    regression=compare(root,rows,summary,samples,pooled)
    delta=paired(rows); spec_ref={(r['system'],r['seed']):r for r in rows}
    specialist_delta=[]
    for r in specialists:
        reference='CLIP joint' if r['system'].startswith('clip') else 'SigLIP joint';base=spec_ref[reference,r['seed']];task=r['task']
        specialist_delta.append(dict(system=r['system'],task=task,reference=reference,seed=r['seed'],**{k:v-base[task+'_'+k] for k,v in r.items() if task+'_'+k in base}))
    lossrows=[dict(kind='joint_system',system=r['system'],seed=r['seed'],alpha_ce=r['alpha_ce'],q0_ce=r['q0_ce'],joint_nll=r['joint_nll']) for r in rows]+[dict(kind='specialist',system=r['system'],seed=r['seed'],**{r['task']+'_ce':r['ce']}) for r in specialists]
    require(verify_artifacts(root)==before,'Historical artifacts changed')
    output.parent.mkdir(parents=True,exist_ok=True); temp=Path(tempfile.mkdtemp(prefix='.t05-stage-',dir=output.parent))
    try:
        for d in ('audit','evaluation/val','provenance'): (temp/d).mkdir(parents=True)
        dest=temp/'evaluation/val'
        exports={'per_seed_metrics':rows,'summary_mean_sd':summary,'specialist_per_seed_metrics':specialists,'specialist_summary_mean_sd':summarize(specialists,('system','task')),'per_class_metrics':perclass,'per_class_summary':summarize(perclass,('kind','system','task','class_index','class_label')),'per_sample_predictions':samples,'paired_seed_differences':delta,'paired_seed_summary':summarize(delta,('system','reference')),'specialist_paired_seed_differences':specialist_delta,'specialist_paired_seed_summary':summarize(specialist_delta,('system','task','reference')),'per_seed_losses':lossrows,'loss_summary_mean_sd':summarize(lossrows,('kind','system')),'original_objective_per_seed':losses,'original_objective_summary':summarize(losses,('role',),fields=list(dict.fromkeys(k for r in losses for k in r if k.startswith('history_') and k not in ('history_path','history_sha256')))+['selected_epoch','completed_epochs'])}
        for name,data in exports.items():write_csv(dest/(name+'.csv'),data)
        for (name,task),cm in pooled.items():np.save(dest/(name.replace(' ','_').replace('α','alpha').replace('+','plus')+'_'+task+'_confusion.npy'),cm)
        write_csv(temp/'provenance/checkpoint_manifest.csv',records)
        write_csv(temp/'provenance/configuration_manifest.csv',[{k:r[k] for k in ('seed','role','run_id','config_path','config_sha256')} for r in records])
        write_json(temp/'audit/historical_regression.json',regression)
        write_json(temp/'audit/provenance_audit.json',dict(status='PASS',cache_count=len(records),checkpoint_config_verification='full_sha256' if full else 'metadata_and_path_only',historical_artifacts_before=before,historical_artifacts_after=before,split_sha256=SPLIT_HASH))
        definitions=dict(class_values={'alpha':ALPHA.tolist(),'q0':Q0.tolist()},joint_mapping='alpha_index*5+q0_index',zero_division=0,topk='stable descending raw logits; joint sum of logits',within='absolute class step <= k; joint both heads',normalization='physical range',loss='natural log CE; joint NLL=sum of head CE; original objective from selected history row',statistics='seed-wise mean and sample SD ddof=1',units='classification fractions; physical errors in parameter units; CE/NLL in nats')
        write_json(temp/'provenance/metric_definitions.json',definitions)
        write_json(dest/'evaluation_manifest.json',dict(schema='t05_01_phase3a_v1',split='val',test_evaluated=False,seeds=list(SEEDS),samples_per_seed=1400,split_sha256=SPLIT_HASH,systems=SYSTEMS,definitions=definitions,provenance=records,artifacts=[dict(path=str(p.relative_to(temp)),sha256=sha(p)) for p in sorted(temp.rglob('*')) if p.is_file()]))
        require(not output.exists(),'Output appeared during evaluation');temp.rename(output)
    finally:
        if temp.exists():shutil.rmtree(temp)
    print('PASS: 18 caches, 18 joint system-seed records, 12 specialists; 522 historical metrics; output:',output)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split-csv',required=True,type=Path);p.add_argument('--output',type=Path,default=Path('results/t05_01/phase3a'));p.add_argument('--full-provenance',action='store_true');args=p.parse_args();evaluate(Path('results/t04_11'),args.split_csv,args.output,args.full_provenance)
if __name__=='__main__':main()
