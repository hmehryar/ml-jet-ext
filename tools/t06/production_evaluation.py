"""T06-02 Stage 2E: explicitly authorized validation-cache-only GPU evaluation."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import torch
from .common import REPO, PROTOCOL_REL, PROTOCOL_SHA256, require, checked_file, inside, sha, git, json_bytes
from .audit_provenance import audit_all, EVAL
from .prepare_legacy_dataset import expected_files, verify_output
from .evaluate_cached import evaluate_conditions, summarize
from .reproduce_historical import compare
from .production_archive import csv_bytes, publish, verify

BASE='b4edbcf5a75f631a446d6a95c9ce974008767788'
BRANCH='feat/t06-02-restricted-inference'
OUTPUT='training_output/T06/t06_02_legacy_inference'
TOKEN='T06-02-STAGE-2E-VALIDATION-ONLY'
ARCHIVE_SHA='85f8e37c31882cca10d7f9865204b7553523094b995d59be321d433e465c133e'
SEEDS=(42,123,2026)
CANDIDATES={'G0':35,'G1a':35,'G1b':12,'factor_full_legacy':28,'factor_range_full':25,'factor_range_legacy':20,'factor_spacing_full':20,'factor_spacing_legacy':16,'factor_legacy_full':15}
ATOL=1e-9
ACCEPTED={
 'docs/T06-02-RESTRICTED-INFERENCE.md':'e428c276475863b03e41fc51d3396e75749b011c501714613347f5ebceaa7a91',
 'tests/test_t06_evaluation.py':'34db9ac7d9b3f61654b51c7445883d79523ba8f8dbc1131b4c0354e4ed123169',
 'tests/test_t06_metrics.py':'12a188072bb72100ba74fcfbd2c4b568d193aecc4543dd14ebcdf46f3ebbf1bb',
 'tests/test_t06_restricted_inference.py':'42fba241930b23155786234bd42c815a120284935e7d0a141c62c4ebf9622efc',
 'tools/t06/evaluate_cached.py':'c886a93ed5a2d3ff12b0c9df3e60ee46070f496fef9c00815cd4f2377862c180',
 'tools/t06/metrics.py':'3a05917161a0507c5cfbcbe3c5650eca433ffa3ac568b3b79739ee6c8d7b8436',
 'tools/t06/reproduce_historical.py':'1b6da0a9807860f02de39359fe12ad7ab8139856b66c32d7022b973090d1a7e9',
 'tools/t06/restricted_inference.py':'56f3a7ed7261e1fc045af34d047d634fe7c319f6bc75f7e4e191bef6bf6a9bf0'}
NEW=('tools/t06/production_evaluation.py','tools/t06/production_archive.py','tests/test_t06_production.py','docs/T06-02-STAGE2E.md')


def source_guard(repo=REPO):
    require(git(repo,'rev-parse','HEAD').decode().strip()==BASE,'Unexpected repository HEAD')
    require(git(repo,'branch','--show-current').decode().strip()==BRANCH,'Unexpected feature branch')
    require(not git(repo,'diff','--name-only',BASE),'Tracked source changed')
    actual=set(git(repo,'ls-files','--others','--exclude-standard','-z').decode().strip('\0').split('\0'))
    require(actual==set(ACCEPTED)|set(NEW),'Unexpected untracked file inventory')
    # Check all accepted sources and pin the new source bytes in the receipt.
    for rel,h in ACCEPTED.items(): checked_file(repo,rel,h)
    return {rel:sha(checked_file(repo,rel)) for rel in sorted(set(ACCEPTED)|set(NEW))}


def gpu_guard():
    visibility=os.environ.get('CUDA_VISIBLE_DEVICES','')
    require(visibility.startswith('MIG-') and ',' not in visibility,'Bind exactly one allocated MIG UUID before launch')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one CUDA device required')
    torch.cuda.init()
    x=torch.tensor([1.,2.,3.],dtype=torch.float64,device='cuda')
    require(x.sum().item()==6.,'CUDA FP64 smoke failed'); torch.cuda.synchronize()
    return dict(torch_version=str(torch.__version__),cuda_runtime=torch.version.cuda,device=torch.cuda.get_device_name(0),numpy_version=np.__version__,backend='cuda',reference='cpu')


def parity(actual, expected, path='root'):
    """Compare complete nested structures, not merely shared scalar keys."""
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),'Parity key mismatch: '+path)
        parts=[parity(actual[k],v,path+'.'+str(k)) for k,v in expected.items()]
    elif isinstance(expected,np.ndarray):
        require(isinstance(actual,np.ndarray) and actual.shape==expected.shape and actual.dtype==expected.dtype,'Array schema mismatch: '+path)
        if expected.dtype.kind=='f':
            require(np.isfinite(actual).all() and np.isfinite(expected).all(),'Nonfinite array: '+path)
            delta=np.abs(actual-expected); err=float(delta.max()) if delta.size else 0.
            require(err<=ATOL,'Array parity mismatch: '+path)
            return dict(float_values=int(delta.size),exact_values=0,max_absolute_difference=err)
        require(np.array_equal(actual,expected),'Exact array mismatch: '+path)
        return dict(float_values=0,exact_values=int(expected.size),max_absolute_difference=0.)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),'List mismatch: '+path)
        parts=[parity(a,b,path+f'[{i}]') for i,(a,b) in enumerate(zip(actual,expected))]
    elif isinstance(expected,(float,np.floating)):
        require(isinstance(actual,(float,np.floating)) and np.isfinite(actual) and np.isfinite(expected),'Invalid float: '+path)
        err=abs(float(actual)-float(expected)); require(err<=ATOL,'Scalar parity mismatch: '+path)
        return dict(float_values=1,exact_values=0,max_absolute_difference=err)
    else:
        require(type(actual)==type(expected) and actual==expected,'Exact parity mismatch: '+path)
        return dict(float_values=0,exact_values=1,max_absolute_difference=0.)
    return dict(float_values=sum(p['float_values'] for p in parts),exact_values=sum(p['exact_values'] for p in parts),max_absolute_difference=max((p['max_absolute_difference'] for p in parts),default=0.))


def validate_conditions(out, cache, p, production=True):
    require(set(out)==set(CANDIDATES),'Condition inventory mismatch')
    ids=cache['sample_ids']; ya=cache['true_alpha']; yq=cache['true_q0']
    keep=np.isin(ya,p['factor_alpha']['legacy']) & np.isin(yq,p['factor_q0']['legacy'])
    if production: require(len(ids)==1400 and int(keep.sum())==480,'Unexpected production sample counts')
    for name,r in out.items():
        mask=np.ones(len(ids),bool) if name=='G0' else keep
        s=r['samples']; n=int(mask.sum()); cand=r['candidate_joint']
        require(len(cand)==CANDIDATES[name] and np.array_equal(s['sample_ids'],ids[mask]),'Candidate/sample mismatch')
        require(np.array_equal(s['true_alpha'],ya[mask]) and np.array_equal(s['true_q0'],yq[mask]),'Truth mismatch')
        rank=s['joint_order']; truth=ya[mask]*5+yq[mask]; pred=s['pred_alpha']*5+s['pred_q0']
        require(rank.shape==(n,len(cand)) and np.all(np.sort(rank,axis=1)==np.array(sorted(cand))),'Invalid joint ranking')
        require(np.array_equal(pred,rank[:,0]) and np.array_equal(s['joint_correct'],pred==truth),'Joint prediction mismatch')
        for k in (1,2,3,5):
            expected=float(np.any(rank[:,:k]==truth[:,None],axis=1).mean())
            require(abs(expected-r['metrics'][f'joint_top{k}'])<1e-12,'Top-k reconstruction mismatch')
        for h,cm in r['confusion'].items():
            require(np.asarray(cm).sum()==n,'Confusion support mismatch')
            require(sum(v['support'] for v in r['per_class'][h])==n,'Per-class support mismatch')
        if name!='G0':
            require(r['source_overlap_diagnostics']['no_detected_overlap']['n']+r['source_overlap_diagnostics']['affected']['n']==n,'Overlap support mismatch')
            if production: require(r['source_overlap_diagnostics']['affected']['n']==240,'Overlap count mismatch')
            require(r['transitions_vs_G1a']['joint']['correct_to_incorrect']==0,'Nested restriction invalidated correct prediction')
    # Full-space G1a must be exactly the retained part of G0.
    for k,v in out['G0']['samples'].items():
        parity(v[keep],out['G1a']['samples'][k],'G0/G1a subset: '+k)
    # Every nested candidate restriction must preserve or improve Top-k correctness
    # and equal the original stable ordering filtered to the retained candidates.
    for name,r in out.items():
        if name=='G0': continue
        base=out['G1a']['samples']['joint_order']; cand=r['candidate_joint']; rank=r['samples']['joint_order']
        require(np.array_equal(base[np.isin(base,cand)].reshape(rank.shape),rank),'Restriction ranking mismatch: '+name)
    return int(len(ids)+8*keep.sum())


def load_inputs():
    source_hashes=source_guard(); environment=gpu_guard()
    p,root,data,audit,overlap,samples,hashes=audit_all()
    _,expected,sums=expected_files(REPO,p,audit,overlap,samples,hashes)
    verify_output(inside(root,p['output_rel']),expected,sums)
    require(tuple(p['training']['seeds'])==SEEDS,'Unexpected seed set')
    overlap_by_id={r['agg_file_path']:int(r['shared_source_occurrences']) for r in samples}
    require(len(overlap_by_id)==480,'Overlap identity mismatch')
    final=inside(root,'training_output/T05/t05_02_extended_joint_results/final_v1')
    table=checked_file(final,'per_reference_metrics.csv',ARCHIVE_SHA)
    with table.open(newline='',encoding='utf8') as f: archived=list(csv.DictReader(f))
    caches={}
    for seed in SEEDS:
        ref=p['historical']['references'][str(seed)]
        rel=EVAL+'/cache/'+ref['checkpoint_sha256']+'/predictions.npz'
        path=checked_file(root,rel,ref['predictions_sha256'])
        with np.load(path,allow_pickle=False) as z: caches[seed]={k:z[k] for k in z.files}
        require(sha(path)==ref['predictions_sha256'],'Cache changed while reading')
    return p,root,audit,expected,overlap_by_id,caches,archived,source_hashes,environment


def historical_check(seed,cache,p,archived,cpu):
    from tools.t05_01.metrics import joint as historical_joint
    ref=p['historical']['references'][str(seed)]
    hist,*_=historical_joint(*(cache[k] for k in ('true_alpha','true_q0','alpha_logits','q0_logits')))
    found=[r for r in archived if r['arm']=='historical' and int(r['seed'])==seed and int(r['budget'])==80 and r['kind']=='cumulative_best' and r['checkpoint_sha256']==ref['checkpoint_sha256'] and int(r['epoch'])==ref['best_epoch']]
    require(len(found)==1 and len(hist)==51,'Historical reference mismatch')
    row=found[0]; require(set(row)-{'arm','seed','budget','kind','epoch','checkpoint_sha256'}==set(hist),'Historical metric schema mismatch')
    old={k:float(row[k]) for k in hist}
    require(int(cpu['samples']['joint_correct'].sum())==ref['joint_correct'],'Historical correct count mismatch')
    return dict(historical_vs_archive=compare(hist,old),cpu_vs_archive=compare(cpu['metrics'],old),cpu_vs_historical=compare(cpu['metrics'],hist))


def artifacts(by_seed, receipt):
    metrics=[]; classes=[]; conf={}; samples=[]; transitions=[]; overlap=[]; grids=[]
    aggregate=summarize(by_seed)
    for seed in SEEDS:
        for name,r in sorted(by_seed[seed].items()):
            prefix=dict(seed=seed,condition=name)
            s=r['samples']; n=len(s['sample_ids'])
            grids.append(dict(**prefix,n=n,candidate_joint_count=len(r['candidate_joint']),candidate_joint=r['candidate_joint'],truth_joint=r['truth_joint']))
            metrics.extend(dict(**prefix,n=n,metric=k,value=v) for k,v in sorted(r['metrics'].items()))
            for h,rows in sorted(r['per_class'].items()):
                classes.extend(dict(**prefix,head=h,**row) for row in rows)
            conf[f'{seed}/{name}']=dict(full=r['confusion'],views=r['confusion_views'])
            for i in range(n):
                row=dict(**prefix)
                for k,v in s.items():
                    row[k]=json.dumps(v[i].tolist(),separators=(',',':')) if v.ndim>1 else v[i].item()
                samples.append(row)
            for h,v in sorted(r.get('transitions_vs_G1a',{}).items()): transitions.append(dict(**prefix,head=h,**v))
            if 'source_overlap_diagnostics' in r:
                d=r['source_overlap_diagnostics']
                for group in ('no_detected_overlap','affected'):
                    overlap.append(dict(**prefix,group=group,alpha_index='',q0_index='',**d[group]))
                for row in d['by_configuration']: overlap.append(dict(**prefix,group='configuration',**row))
    summary=[dict(condition=name,metric=k,**v) for name,rs in aggregate['summary'].items() for k,v in rs.items()]
    def contrasts(key):
        return [dict(contrast=name,metric=k,mean=v['mean'],sample_sd=v['sample_sd'],**{f'seed_{s}':v['seed_values'][str(s)] for s in SEEDS}) for name,rs in aggregate[key].items() for k,v in rs.items()]
    return {'provenance/production_receipt.json':json_bytes(receipt),
            'metrics/per_seed.csv':csv_bytes(metrics),'metrics/per_class.csv':csv_bytes(classes),
            'metrics/summary_mean_sd.csv':csv_bytes(summary),'metrics/condition_grids.json':json_bytes(grids),
            'predictions/per_sample.csv':csv_bytes(samples),'confusion_matrices/confusion.json':json_bytes(conf),
            'paired_comparisons/seed_differences.csv':csv_bytes(contrasts('paired')),
            'paired_comparisons/transitions.csv':csv_bytes(transitions),
            'factorial/effects.csv':csv_bytes(contrasts('factorial_effects')),
            'metrics/source_overlap.csv':csv_bytes(overlap)}


def run(args):
    require(args.authorization==TOKEN,'Explicit Stage 2E authorization token required')
    p,root,audit,inputs,overlap,caches,archived,source_hashes,environment=load_inputs()
    out=inside(root,OUTPUT)
    if args.preflight:
        require(not out.exists(),'Production output already exists; use verify or apply')
        return dict(status='PREFLIGHT_PASS',output=str(out),environment=environment,source_sha256=source_hashes,restricted_inference_performed=False,held_out_accessed=False)
    gpu_all={}; cpu_all={}; reports={}; total=0
    for seed in SEEDS:
        cache=caches[seed]
        gpu=evaluate_conditions(cache,p,'cuda',overlap)
        cpu=evaluate_conditions(cache,p,'cpu',overlap)
        total+=validate_conditions(gpu,cache,p)
        validate_conditions(cpu,cache,p)
        reports[str(seed)]=dict(historical=historical_check(seed,cache,p,archived,cpu['G0']),conditions={name:parity(gpu[name],cpu[name],name) for name in sorted(cpu)})
        gpu_all[seed]=gpu; cpu_all[seed]=cpu
    require(total==15720,'Unexpected observation count')
    aggregate_parity=parity(summarize(gpu_all),summarize(cpu_all),'aggregate')
    require(source_guard()==source_hashes,'Evaluation source changed during execution')
    receipt=dict(status='PASS',scope='validation_only_cached_logits',protocol_sha256=PROTOCOL_SHA256,base_commit=BASE,
                 authorization=TOKEN,source_sha256=source_hashes,environment=environment,inputs_sha256=inputs,
                 historical_metrics_sha256=ARCHIVE_SHA,seeds=list(SEEDS),conditions=27,observations=total,
                 per_seed_parity=reports,aggregate_parity=aggregate_parity,parity_atol=ATOL,
                 restricted_inference_performed=True,production_training_performed=False,held_out_accessed=False,checkpoint_deserialization=False)
    raw=artifacts(gpu_all,receipt)
    raw['provenance/input_audit.json']=json_bytes(audit)
    raw['provenance/protocol_v1.json']=checked_file(REPO,PROTOCOL_REL,PROTOCOL_SHA256).read_bytes()
    raw['provenance/source_overlap_by_config.csv']=checked_file(inside(root,p['output_rel']),'source_overlap_by_config.csv',inputs['source_overlap_by_config.csv']).read_bytes()
    status=publish(out,raw) if args.apply else 'VERIFIED'
    count=verify(out,raw)
    return dict(status=status,output=str(out),files_verified=count,conditions=27,observations=total,
                checksum_manifest_sha256=sha(out/'SHA256SUMS'),joint_top1={k:v['joint_top1'] for k,v in summarize(gpu_all)['summary'].items()},
                max_cpu_cuda_absolute_difference=max([aggregate_parity['max_absolute_difference']]+[x['max_absolute_difference'] for r in reports.values() for x in r['conditions'].values()]),held_out_accessed=False,production_training_performed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    for mode in ('preflight','apply','verify'): modes.add_argument('--'+mode,action='store_true')
    parser.add_argument('--authorization',required=True)
    args=parser.parse_args()
    print(json.dumps(run(args),indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__': main()
