"""Read-only G0 reproduction only. No live G1/factorial entry point."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .common import REPO, checked_file, inside, require, sha
from .audit_provenance import audit_all, EVAL
from .prepare_legacy_dataset import expected_files, verify_output
from .metrics import evaluate

BASE='b4edbcf5a75f631a446d6a95c9ce974008767788'


def compare(actual, expected, atol=1e-10):
    if not expected or not set(expected)<=set(actual):raise ValueError('Incomplete metric comparison')
    errors={k:abs(float(actual[k])-float(v)) for k,v in expected.items()}
    if not all(np.isfinite(v) and v<=atol for v in errors.values()):
        raise ValueError('Metric mismatch: '+str({k:v for k,v in errors.items() if not np.isfinite(v) or v>atol}))
    return dict(metrics_checked=len(errors),max_absolute_difference=max(errors.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    from .common import git
    git(REPO,'merge-base','--is-ancestor',BASE,'HEAD')
    p,root,data,audit,overlap,samples,hashes=audit_all()
    _,expected,sums=expected_files(REPO,p,audit,overlap,samples,hashes)
    verify_output(inside(root,p['output_rel']),expected,sums)
    # Verify archived CSV against its archived checksum inventory. Independent
    # historical implementation and protocol-pinned correct counts are checked too.
    final=inside(root,'training_output/T05/t05_02_extended_joint_results/final_v1')
    manifest=checked_file(final,'SHA256SUMS')
    matches=[line.split() for line in manifest.read_text().splitlines() if line.split() and line.split()[-1] in ('per_reference_metrics.csv','./per_reference_metrics.csv')]
    require(len(matches)==1 and len(matches[0])==2,'Archived metric checksum missing or ambiguous')
    table=checked_file(final,'per_reference_metrics.csv',matches[0][0])
    with table.open(newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
    from tools.t05_01.metrics import joint as historical_joint
    av,qv=p['full']['alpha'],p['full']['q0']; ai,qi=list(range(len(av))),list(range(len(qv)))
    reports={}
    for seed in p['training']['seeds']:
        ref=p['historical']['references'][str(seed)]
        rel=EVAL+'/cache/'+ref['checkpoint_sha256']+'/predictions.npz'
        path=checked_file(root,rel,ref['predictions_sha256'])
        with np.load(path,allow_pickle=False) as c: ya,yq,a,q=(c[k] for k in ('true_alpha','true_q0','alpha_logits','q0_logits'))
        hist,*_=historical_joint(ya,yq,a,q)
        found=[r for r in rows if r['arm']=='historical' and int(r['seed'])==seed and int(r['budget'])==80 and r['kind']=='cumulative_best' and r['checkpoint_sha256']==ref['checkpoint_sha256'] and int(r['epoch'])==ref['best_epoch']]
        require(len(found)==1,'Historical metric row missing or ambiguous')
        row=found[0]; metadata={'arm','seed','budget','kind','epoch','checkpoint_sha256'}
        require(set(row)-metadata==set(hist),'Historical metric schema mismatch')
        archived={k:float(row[k]) for k in hist}
        cpu=evaluate(ya,yq,a,q,av,qv,ai,qi,ai,qi,'cpu')
        require(int(cpu['samples']['joint_correct'].sum())==ref['joint_correct'],'Pinned joint count mismatch')
        require(len(hist)==51,'Historical reference metric count changed')
        report={'n':len(ya),'joint_correct':int(cpu['samples']['joint_correct'].sum()),
                'joint_top1':cpu['metrics']['joint_top1'],'alpha_accuracy':cpu['metrics']['alpha_accuracy'],
                'q0_accuracy':cpu['metrics']['q0_accuracy'],
                'historical_vs_archive':compare(hist,archived),'cpu_vs_historical':compare(cpu['metrics'],hist),'cpu_vs_archive':compare(cpu['metrics'],archived)}
        if args.device=='cuda':
            gpu=evaluate(ya,yq,a,q,av,qv,ai,qi,ai,qi,'cuda')
            report['cuda_vs_cpu']=compare(gpu['metrics'],cpu['metrics'],1e-9)
            for k,v in cpu['samples'].items():
                w=gpu['samples'][k]
                require(np.array_equal(v,w) if v.dtype.kind in 'biu' else np.allclose(v,w,rtol=0,atol=1e-9),f'CUDA sample mismatch: {k}')
            require(cpu['confusion']==gpu['confusion'] and cpu['per_class']==gpu['per_class'],'CUDA class metric mismatch')
        reports[str(seed)]=report
    print(json.dumps(dict(status='PASS',device=args.device,scope='G0_historical_reproduction_only',seeds=reports,
                          archive_metrics_sha256=sha(table),restricted_inference_performed=False,held_out_accessed=False,
                          production_training_performed=False,torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                          cuda_device=torch.cuda.get_device_name(0) if args.device=='cuda' else None),indent=2,sort_keys=True))

if __name__=='__main__':main()
