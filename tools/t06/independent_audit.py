"""Stage 2F: independent validation-cache audit; no production metric imports."""
import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from itertools import product
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from .common import REPO, PROTOCOL_REL, PROTOCOL_SHA256, checked_file, inside, sha, digest, require, json_bytes, git
# Only filesystem publication is shared with Stage 2E, never scoring code.
from .production_archive import publish, verify, csv_bytes

BASE='b4edbcf5a75f631a446d6a95c9ce974008767788'
BRANCH='feat/t06-02-restricted-inference'
ROOT=Path('/rs/rs_grp_mljet/ml-jet-ext')
T06='training_output/T06/'
PROD=T06+'t06_02_legacy_inference'
AUDIT=T06+'t06_02_independent_audit'
REPORT=T06+'t06_02_scientific_reporting'
PIN='42c424b19f485afb9bd3ed7a206a006aed70a9944cbb339ed733558e2cfc0b04'
TOKEN='T06-02-STAGE-2FG-VALIDATION-ONLY'
SEEDS=(42,123,2026)
ATOL=1e-9
FILES={'provenance/production_receipt.json','provenance/input_audit.json','provenance/protocol_v1.json','provenance/source_overlap_by_config.csv','metrics/per_seed.csv','metrics/per_class.csv','metrics/summary_mean_sd.csv','metrics/condition_grids.json','metrics/source_overlap.csv','predictions/per_sample.csv','confusion_matrices/confusion.json','paired_comparisons/seed_differences.csv','paired_comparisons/transitions.csv','factorial/effects.csv'}
NEW={'tools/t06/independent_audit.py','tools/t06/report_inference.py','tests/test_t06_independent_audit.py','docs/T06-02-STAGE2FG.md'}


def read_archive(path, pin=None, names=None):
    path=Path(path)
    require(path.is_dir() and not path.is_symlink(),'Unsafe archive')
    manifest=checked_file(path,'SHA256SUMS',pin).read_bytes()
    raw={}
    for line in manifest.decode('ascii').splitlines():
        h,k=line.split('  ',1)
        require(k not in raw and k!='SHA256SUMS','Duplicate or recursive checksum')
        raw[k]=checked_file(path,k,h).read_bytes()
        require(digest(raw[k])==h,'Artifact changed while reading')
    if names is not None: require(set(raw)==names,'Unexpected artifact names')
    verify(path,raw)
    require((path/'SHA256SUMS').read_bytes()==manifest,'Manifest changed')
    return raw,digest(manifest)


def rows(raw):
    r=csv.DictReader(io.StringIO(raw.decode('utf8'),newline=''))
    require(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),'Bad CSV header')
    out=list(r)
    require(all(None not in x and all(v is not None for v in x.values()) for x in out),'Malformed CSV')
    return out


def name(a,q):
    return 'G1a' if (a,q)==('full','full') else 'G1b' if (a,q)==('legacy','legacy') else f'factor_{a}_{q}'


def grids(p):
    fa,fq=list(range(7)),list(range(5)); la,lq=p['factor_alpha']['legacy'],p['factor_q0']['legacy']
    yield 'G0',fa,fq,fa,fq
    for a,q in product(p['factor_alpha'],p['factor_q0']):
        yield name(a,q),p['factor_alpha'][a],p['factor_q0'][q],la,lq


def stable_order(x, indices):
    return np.asarray(indices)[np.argsort(-x,axis=1,kind='stable')]


def logprob(x):
    x=x.astype(np.float64); z=x-x.max(axis=1,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1,keepdims=True))


def classify(y,z,truth,candidates,n):
    labels=list(range(n)); cm=confusion_matrix(y,z,labels=labels)
    pr,re,f,s=precision_recall_fscore_support(y,z,labels=labels,zero_division=0)
    acc=float(np.mean(y==z)); outside=[i for i in candidates if i not in truth]
    m=dict(accuracy=acc,macro_f1=float(np.mean(f[truth])),weighted_f1=float(np.dot(f,s)/len(y)),micro_f1=acc,macro_recall=float(np.mean(re[truth])),out_of_truth_space=float(np.mean(~np.isin(z,truth))))
    cls=[dict(class_index=i,precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i]),predicted=int(cm[:,i].sum()),retained_truth=i in truth) for i in labels]
    view=dict(truth_indices=truth,candidate_indices=candidates,rectangular=cm[np.ix_(truth,candidates)].tolist(),collapsed_columns=truth+['outside_truth_space'],collapsed=np.column_stack([cm[np.ix_(truth,truth)],cm[np.ix_(truth,outside)].sum(1)]).tolist())
    require(cm.sum()==len(y),'Confusion count mismatch')
    return m,cls,cm.tolist(),view


def ranks(m,y,order):
    for k in (1,2,3,5):
        if k>order.shape[1]:continue
        acc=float(np.any(order[:,:k]==y[:,None],axis=1).mean()); chance=k/order.shape[1]
        m.update({f'top{k}':acc,f'top{k}_chance':chance})
        if chance<1:m[f'top{k}_chance_adjusted']=(acc-chance)/(1-chance)


def reconstruct(c,p,ai,qi,ta,tq,mask):
    ids=c['sample_ids'][mask]; ya=c['true_alpha'][mask]; yq=c['true_q0'][mask]
    a=c['alpha_logits'][mask]; q=c['q0_logits'][mask]
    jc=[i*5+j for i in ai for j in qi]; jt=[i*5+j for i in ta for j in tq]
    ao=stable_order(a[:,ai],ai); qo=stable_order(q[:,qi],qi)
    jo=stable_order((a[:,ai,None]+q[:,None,qi]).reshape(len(ids),-1),jc)
    pa,pq=ao[:,0],qo[:,0]; y=ya*5+yq; z=pa*5+pq
    require(np.array_equal(z,jo[:,0]),'Marginal/joint top1 discrepancy')
    ma=np.exp(logprob(a))[:,ai].sum(1); mq=np.exp(logprob(q))[:,qi].sum(1)
    excluded=[np.clip(1-ma,0,1),np.clip(1-mq,0,1),np.clip(1-ma*mq,0,1)]
    metrics={}; classes={}; full={}; views={}; ds=[]; es=[]
    for h,t,b,order,x,values,cand,truth,den,tol,ex in [
        ('alpha',ya,pa,ao,a,p['full']['alpha'],ai,ta,p['evaluation']['normalization']['alpha'],.05,excluded[0]),
        ('q0',yq,pq,qo,q,p['full']['q0'],qi,tq,p['evaluation']['normalization']['q0'],.5,excluded[1])]:
        m,classes[h],full[h],views[h]=classify(t,b,truth,cand,len(values))
        loc={v:i for i,v in enumerate(cand)}; ti=np.array([loc[i] for i in t]); bi=np.array([loc[i] for i in b])
        d=np.abs(ti-bi); v=np.asarray(values); e=np.abs(v[t]-v[b]); ds.append(d);es.append(e)
        m.update(mae_class_steps=float(d.mean()),rmse_class_steps=float(np.sqrt(np.mean(d**2))),mae_physical=float(e.mean()),rmse_physical=float(np.sqrt(np.mean(e**2))),ce=float(-logprob(x[:,cand])[np.arange(len(t)),ti].mean()),excluded_probability_mass=float(ex.mean()))
        for k in ('mae','rmse'):m['normalized_'+k+'_physical']=m[k+'_physical']/den
        for k in (0,1,2):m[f'within{k}']=float((d<=k).mean())
        for k in (1,2):m[f'physical_within{k}']=float((e<=k*tol+1e-12).mean())
        ranks(m,t,order); metrics.update({h+'_'+k:v for k,v in m.items()})
    m,classes['joint'],full['joint'],views['joint']=classify(y,z,jt,jc,35)
    ranks(m,y,jo)
    for k in (0,1,2):m[f'within{k}']=float(((ds[0]<=k)&(ds[1]<=k)).mean())
    for k in (1,2):m[f'physical_within{k}']=float(((es[0]<=k*.05+1e-12)&(es[1]<=k*.5+1e-12)).mean())
    m.update(nll=metrics['alpha_ce']+metrics['q0_ce'],excluded_probability_mass=float(excluded[2].mean()))
    metrics.update({'joint_'+k:v for k,v in m.items()})
    samples=dict(sample_ids=ids,true_alpha=ya,true_q0=yq,pred_alpha=pa,pred_q0=pq,joint_correct=y==z,alpha_error=es[0],q0_error=es[1],joint_order=jo,alpha_excluded=excluded[0],q0_excluded=excluded[1],joint_excluded=excluded[2])
    return dict(metrics=metrics,classes=classes,conf=dict(full=full,views=views),samples=samples,candidate_joint=jc,truth_joint=jt)


def trans(a,b):
    out=dict(correct_to_correct=int(np.sum(a&b)),correct_to_incorrect=int(np.sum(a&~b)),incorrect_to_correct=int(np.sum(~a&b)),incorrect_to_incorrect=int(np.sum(~a&~b)))
    require(out['correct_to_incorrect']==0,'Restriction invalidated correct prediction');return out


def stat(x):
    return dict(mean=float(np.mean(x)),sample_sd=float(np.std(x,ddof=1)))


def expected_tables(caches,p,overlap):
    tab={k:[] for k in ('metrics/per_seed.csv','metrics/per_class.csv','metrics/summary_mean_sd.csv','metrics/source_overlap.csv','predictions/per_sample.csv','paired_comparisons/transitions.csv','paired_comparisons/seed_differences.csv','factorial/effects.csv')}
    gs=[];conf={}; allm={}; nobs=0
    for seed in SEEDS:
        c=caches[seed]; keep=np.isin(c['true_alpha'],p['factor_alpha']['legacy'])&np.isin(c['true_q0'],p['factor_q0']['legacy'])
        require(set(c['sample_ids'][keep])==set(overlap),'Overlap identity mismatch')
        by={n:reconstruct(c,p,ai,qi,ta,tq,np.ones(len(keep),bool) if n=='G0' else keep) for n,ai,qi,ta,tq in grids(p)}
        allm[seed]={n:r['metrics'] for n,r in by.items()}
        base=by['G1a']['samples']
        for n,r in by.items():
            prefix=dict(seed=seed,condition=n); s=r['samples']; count=len(s['sample_ids']);nobs+=count
            gs.append(dict(**prefix,n=count,candidate_joint_count=len(r['candidate_joint']),candidate_joint=r['candidate_joint'],truth_joint=r['truth_joint']))
            tab['metrics/per_seed.csv'] += [dict(**prefix,n=count,metric=k,value=v) for k,v in r['metrics'].items()]
            for h,rs in r['classes'].items():tab['metrics/per_class.csv'] += [dict(**prefix,head=h,**row) for row in rs]
            conf[f'{seed}/{n}']=r['conf']
            for i in range(count):
                tab['predictions/per_sample.csv'].append(dict(**prefix,**{k:json.dumps(v[i].tolist(),separators=(',',':')) if v.ndim>1 else v[i].item() for k,v in s.items()}))
            if n=='G0':continue
            require(np.array_equal(base['sample_ids'],s['sample_ids']),'Legacy identity/order mismatch')
            rank=base['joint_order']; require(np.array_equal(rank[np.isin(rank,r['candidate_joint'])].reshape(s['joint_order'].shape),s['joint_order']),'Nested ranking mismatch')
            for h in ('alpha','q0','joint'):
                a=base['joint_correct'] if h=='joint' else base['true_'+h]==base['pred_'+h]
                b=s['joint_correct'] if h=='joint' else s['true_'+h]==s['pred_'+h]
                tab['paired_comparisons/transitions.csv'].append(dict(**prefix,head=h,**trans(a,b)))
            counts=np.array([overlap[i] for i in s['sample_ids']]);a=s['true_alpha'];q=s['true_q0']
            groups=[('no_detected_overlap','','',counts==0),('affected','','',counts>0)]+[('configuration',int(i),int(j),(a==i)&(q==j)) for i,j in sorted(set(zip(a,q)))]
            for group,i,j,m in groups:
                def avg(v):return float(np.mean(v[m])) if m.any() else None
                tab['metrics/source_overlap.csv'].append(dict(**prefix,group=group,alpha_index=i,q0_index=j,n=int(m.sum()),affected=int(np.sum(counts[m]>0)),shared_source_occurrences=int(counts[m].sum()),joint_accuracy=avg(s['joint_correct']),alpha_accuracy=avg(a==s['pred_alpha']),q0_accuracy=avg(q==s['pred_q0']),alpha_mae=avg(s['alpha_error']),q0_mae=avg(s['q0_error'])))
    for n,ms in allm[42].items():
        for k in ms:tab['metrics/summary_mean_sd.csv'].append(dict(condition=n,metric=k,**stat([allm[s][n][k] for s in SEEDS])))
    def contrast(dest,label,terms,factor=False):
        keys=set.intersection(*(set(allm[s][n]) for s in SEEDS for n,w in terms))
        for k in sorted(keys):
            if factor and (k.endswith('_chance') or 'class_steps' in k or ('physical_within' not in k and k.endswith(('_within0','_within1','_within2')))):continue
            vals=[sum(w*allm[s][n][k] for n,w in terms) for s in SEEDS]
            tab[dest].append(dict(contrast=label,metric=k,**stat(vals),**{f'seed_{s}':v for s,v in zip(SEEDS,vals)}))
    for l,r in [('G1a','G0'),('G1b','G1a')]+[(n,'G1a') for n in sorted(allm[42]) if n.startswith('factor_')]:contrast('paired_comparisons/seed_differences.csv',l+'-'+r,[(l,1),(r,-1)])
    def f(label,terms):contrast('factorial/effects.csv',label,[(name(a,q),w) for a,q,w in terms],True)
    for q in ('full','legacy'):
        for a in ('range','spacing'):f('alpha_'+a+'_at_q_'+q,[(a,q,1),('full',q,-1)])
        f('alpha_range_spacing_interaction_at_q_'+q,[('legacy',q,1),('range',q,-1),('spacing',q,-1),('full',q,1)])
    for a in ('full','range','spacing','legacy'):f('q_range_at_alpha_'+a,[(a,'legacy',1),(a,'full',-1)])
    for a in ('range','spacing','legacy'):f('alpha_'+a+'_q_range_interaction',[(a,'legacy',1),(a,'full',-1),('full','legacy',-1),('full','full',1)])
    f('three_way_interaction',[(a,q,w*z) for a,w in [('legacy',1),('range',-1),('spacing',-1),('full',1)] for q,z in [('legacy',1),('full',-1)]])
    return tab,gs,conf,nobs

ACCEPTED={'docs/T06-02-RESTRICTED-INFERENCE.md': 'e428c276475863b03e41fc51d3396e75749b011c501714613347f5ebceaa7a91', 'docs/T06-02-STAGE2E.md': '5ff97626f76bd14a8c6a413d0736f2ec86ff97312b62d7b4fabff60448249b24', 'tests/test_t06_evaluation.py': '34db9ac7d9b3f61654b51c7445883d79523ba8f8dbc1131b4c0354e4ed123169', 'tests/test_t06_metrics.py': '12a188072bb72100ba74fcfbd2c4b568d193aecc4543dd14ebcdf46f3ebbf1bb', 'tests/test_t06_production.py': 'bbf42f8fe3a33ee16ae2070097c7d3137c9f680f98c41819dee341a7f98df9c5', 'tests/test_t06_restricted_inference.py': '42fba241930b23155786234bd42c815a120284935e7d0a141c62c4ebf9622efc', 'tools/t06/evaluate_cached.py': 'c886a93ed5a2d3ff12b0c9df3e60ee46070f496fef9c00815cd4f2377862c180', 'tools/t06/metrics.py': '3a05917161a0507c5cfbcbe3c5650eca433ffa3ac568b3b79739ee6c8d7b8436', 'tools/t06/production_archive.py': '5e034113f680b51315b8dc1631b29a2d2b99c1d8256052c1f677697f0409ade1', 'tools/t06/production_evaluation.py': '13f206dc6290145b97fc3c02593fce8d5afc6c23e595e1e4cd4baecbfb5f2f40', 'tools/t06/reproduce_historical.py': '1b6da0a9807860f02de39359fe12ad7ab8139856b66c32d7022b973090d1a7e9', 'tools/t06/restricted_inference.py': '56f3a7ed7261e1fc045af34d047d634fe7c319f6bc75f7e4e191bef6bf6a9bf0'}

KEYS={'metrics/per_seed.csv':('seed','condition','metric'),'metrics/per_class.csv':('seed','condition','head','class_index'),'metrics/summary_mean_sd.csv':('condition','metric'),'metrics/source_overlap.csv':('seed','condition','group','alpha_index','q0_index'),'predictions/per_sample.csv':('seed','condition','sample_ids'),'paired_comparisons/transitions.csv':('seed','condition','head'),'paired_comparisons/seed_differences.csv':('contrast','metric'),'factorial/effects.csv':('contrast','metric')}


def compare_table(actual,expected,keys,label):
    def index(records):
        out={}
        for r in records:
            key=tuple(str(r[k]) for k in keys)
            require(key not in out,'Duplicate row: '+label);out[key]=r
        return out
    a,e=index(actual),index(expected)
    require(set(a)==set(e),'Row key mismatch: '+label)
    n=0; maxerr=0.; diffs=[]
    for key,r in e.items():
        v=a[key]; require(set(v)==set(r),'Column mismatch: '+label)
        for k,x in r.items():
            if isinstance(x,(float,np.floating)):
                z=float(v[k]); err=abs(z-x)
                require(np.isfinite(z) and err<=ATOL,f'Numeric mismatch: {label} {key} {k}: {z} vs {x}')
                maxerr=max(maxerr,err);n+=1
            else:require(v[k]==('' if x is None else str(x)),f'Exact mismatch: {label} {key} {k}')
        if label=='metrics/per_seed.csv':diffs.append(dict(**r,published_value=float(v['value']),absolute_difference=abs(float(v['value'])-r['value'])))
    return dict(artifact=label,rows=len(e),float_values_checked=n,max_absolute_difference=maxerr),diffs


def compare_all(raw,tab,gs,conf):
    checks=[]; diffs=[]
    for label,expected in tab.items():
        result,d=compare_table(rows(raw[label]),expected,KEYS[label],label);checks.append(result);diffs+=d
    actual=json.loads(raw['metrics/condition_grids.json']); key=lambda x:(x['seed'],x['condition'])
    require(sorted(actual,key=key)==sorted(gs,key=key),'Condition grid mismatch')
    require(json.loads(raw['confusion_matrices/confusion.json'])==conf,'Confusion matrices/views mismatch')
    checks += [dict(artifact='metrics/condition_grids.json',rows=len(gs),float_values_checked=0,max_absolute_difference=0.),dict(artifact='confusion_matrices/confusion.json',rows=len(conf),float_values_checked=0,max_absolute_difference=0.)]
    return checks,diffs


def source_guard():
    require(git(REPO,'rev-parse','HEAD').decode().strip()==BASE,'Unexpected HEAD')
    require(git(REPO,'branch','--show-current').decode().strip()==BRANCH,'Unexpected branch')
    require(not git(REPO,'diff','--name-only',BASE),'Tracked files changed')
    actual=set(git(REPO,'ls-files','--others','--exclude-standard','-z').decode().strip('\0').split('\0'))
    require(actual==set(ACCEPTED)|NEW,'Unexpected untracked source inventory')
    for k,h in ACCEPTED.items():checked_file(REPO,k,h)
    return {k:sha(checked_file(REPO,k)) for k in sorted(NEW)}


def load_inputs():
    sources=source_guard(); root=ROOT.resolve(strict=True)
    raw,pin=read_archive(inside(root,PROD),PIN,FILES)
    pbytes=checked_file(REPO,PROTOCOL_REL,PROTOCOL_SHA256).read_bytes()
    require(raw['provenance/protocol_v1.json']==pbytes,'Protocol mismatch');p=json.loads(pbytes)
    receipt=json.loads(raw['provenance/production_receipt.json']); audit=json.loads(raw['provenance/input_audit.json'])
    require(receipt['status']=='PASS' and receipt['conditions']==27 and receipt['observations']==15720 and receipt['source_sha256']==ACCEPTED and receipt['seeds']==list(SEEDS),'Production receipt mismatch')
    for r in (receipt,audit):
        require(r['held_out_accessed'] is False and r['production_training_performed'] is False and r['checkpoint_deserialization'] is False,'Unexpected scope')
    require(receipt['protocol_sha256']==PROTOCOL_SHA256 and receipt['base_commit']==BASE,'Production provenance mismatch')
    # Read the published validation metadata only; no held-out path discovery.
    val=checked_file(inside(root,p['dataset_rel']),'splits/val.csv',p['split_hashes']['val'])
    labels={}
    for r in rows(val.read_bytes()):
        i=r['agg_file_path'];require(i not in labels,'Duplicate validation identity')
        labels[i]=(p['full']['alpha'].index(float(r['alpha'])),p['full']['q0'].index(float(r['q0'])))
    require(sha(val)==p['split_hashes']['val'] and len(labels)==1400 and set(Counter(labels.values()).values())=={40},'Validation support mismatch')
    old=inside(root,p['output_rel']); oldraw,oldpin=read_archive(old,names={'audit.json','class_mapping.json','protocol_v1.json','source_overlap_by_config.csv','source_overlap_by_sample.csv','splits/train.csv','splits/val.csv'})
    require({k:digest(v) for k,v in oldraw.items()}==receipt['inputs_sha256'],'T06-01 inputs mismatch')
    require(oldraw['source_overlap_by_config.csv']==raw['provenance/source_overlap_by_config.csv'],'Overlap config changed')
    overlap={r['agg_file_path']:int(r['shared_source_occurrences']) for r in rows(oldraw['source_overlap_by_sample.csv'])}
    require(len(overlap)==480 and sum(v>0 for v in overlap.values())==240 and sum(overlap.values())==8615 and all(0<=v<=500 for v in overlap.values()),'Overlap counts mismatch')
    caches={}; ids0=None
    for seed in SEEDS:
        ref=p['historical']['references'][str(seed)]; path=checked_file(root,'training_output/T05/t05_02_extended_joint_evaluation_v1/cache/'+ref['checkpoint_sha256']+'/predictions.npz',ref['predictions_sha256'])
        with np.load(path,allow_pickle=False) as z:c={k:z[k] for k in z.files}
        require(sha(path)==ref['predictions_sha256'],'Cache changed')
        require(set(c)=={'sample_ids','true_alpha','true_q0','alpha_logits','q0_logits'},'Cache schema mismatch')
        ids=c['sample_ids']; a=c['true_alpha']; q=c['true_q0']
        require(ids.shape==a.shape==q.shape==(1400,) and ids.dtype.kind=='U' and a.dtype==q.dtype==np.int64 and len(set(ids))==1400 and set(ids)==set(labels),'Cache identity mismatch')
        require(all(labels[i]==(x,y) for i,x,y in zip(ids,a,q)),'Cache labels mismatch')
        require(ids0 is None or np.array_equal(ids,ids0),'Cross-seed order mismatch');ids0=ids
        for k,n in [('alpha_logits',7),('q0_logits',5)]:require(c[k].shape==(1400,n) and c[k].dtype==np.float32 and np.isfinite(c[k]).all(),'Invalid logits')
        caches[seed]=c
    return root,raw,p,caches,overlap,sources,oldpin


def build():
    import sklearn
    root,raw,p,caches,overlap,sources,oldpin=load_inputs()
    tab,gs,conf,nobs=expected_tables(caches,p,overlap)
    require(nobs==15720 and len(gs)==27,'Observation count mismatch')
    checks,diffs=compare_all(raw,tab,gs,conf)
    for seed in SEEDS:
        n=sum(r['joint_correct'] for r in tab['predictions/per_sample.csv'] if r['seed']==seed and r['condition']=='G0')
        require(n==p['historical']['references'][str(seed)]['joint_correct'],'Historical count mismatch')
    require(source_guard()==sources,'Audit source changed')
    read_archive(inside(root,PROD),PIN,FILES)
    receipt=dict(status='PASS',scope='validation_only_cached_logits',production_manifest_sha256=PIN,protocol_sha256=PROTOCOL_SHA256,t06_01_manifest_sha256=oldpin,source_sha256=sources,conditions=27,observations=nobs,artifacts_reconstructed=10,scalar_metric_rows=len(diffs),float_values_checked=sum(r['float_values_checked'] for r in checks),max_absolute_difference=max(r['max_absolute_difference'] for r in checks),atol=ATOL,numpy_version=np.__version__,sklearn_version=sklearn.__version__,held_out_accessed=False,production_training_performed=False,checkpoint_deserialization=False)
    result={'audit_receipt.json':json_bytes(receipt),'artifact_checks.csv':csv_bytes(checks),'metric_reconstruction.csv':csv_bytes(sorted(diffs,key=lambda r:(r['seed'],r['condition'],r['metric']))),'transition_audit.csv':csv_bytes(tab['paired_comparisons/transitions.csv']),'factorial_audit.csv':csv_bytes(tab['factorial/effects.csv'])}
    return root,result,raw


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--apply',action='store_true');g.add_argument('--verify',action='store_true');parser.add_argument('--authorization',required=True)
    args=parser.parse_args();require(args.authorization==TOKEN,'Explicit Stage 2FG authorization required')
    root,raw,_=build();out=inside(root,AUDIT)
    status=publish(out,raw) if args.apply else 'VERIFIED'; count=verify(out,raw)
    print(json.dumps(dict(status=status,files_verified=count,checksum_manifest_sha256=sha(out/'SHA256SUMS'),output=str(out),audit=json.loads(raw['audit_receipt.json'])),indent=2,sort_keys=True))

if __name__=='__main__':main()
