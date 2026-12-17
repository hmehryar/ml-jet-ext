"""Stage 2G.3: presentation-only revision of the immutable audited report."""
import argparse
import io
import json
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import independent_audit as audit
from .common import REPO, PROTOCOL_REL, PROTOCOL_SHA256, checked_file, inside, sha, require, json_bytes, digest
from .production_archive import publish, verify

TOKEN='T06-02-STAGE-2G3-REPORTING-ONLY'
AUDIT_PIN='6fa300b7be83404f9a0889711039907cba2da4f0d3ae054ba2a1706663b17d21'
REPORT_PIN='f85b51009ed7cd6c4d61745b0a52d4f1cea10af99da3c605913016d8e1cc2eca'
TARGET=audit.T06+'t06_02_scientific_reporting_v2'
HEADS=('alpha','q0','joint')
OLD_CAPTION='Pooled seed confusion counts, row-normalized for display; indices are global classes (joint = α-index × 5 + Q₀-index). Out retains predictions outside legacy truth space; repeated seeds are not independent samples.'
CAPTIONS={h:'Pooled seed confusion counts, row-normalized for display; ticks show '+label+'. Outside legacy retains predictions outside the legacy truth space (zero for G1b); repeated seeds are not independent samples.' for h,label in [('alpha','physical αₛ values'),('q0','physical Q₀ values in GeV'),('joint','physical (αₛ, Q₀) tuples, with Q₀ in GeV and separators between αₛ groups')]}


def physical_labels(p,head,indices):
    a,q=p['full']['alpha'],p['full']['q0']; n={'alpha':len(a),'q0':len(q),'joint':len(a)*len(q)}[head]
    require(all(type(i)==int and 0<=i<n for i in indices) and len(set(indices))==len(indices),'Invalid global class indices')
    if head=='alpha':return [f'{a[i]:.2f}' for i in indices]
    if head=='q0':return [f'{q[i]:.1f}' for i in indices]
    return [f'({a[i//len(q)]:.2f}, {q[i%len(q)]:.1f})' for i in indices]


def pool(conf,p,head,condition):
    a,q=p['full']['alpha'],p['full']['q0']; la=p['factor_alpha']['legacy']; lq=p['factor_q0']['legacy']; nq=len(q)
    truth={'alpha':la,'q0':lq,'joint':[i*nq+j for i in la for j in lq]}[head]
    full={'alpha':list(range(len(a))),'q0':list(range(nq)),'joint':list(range(len(a)*nq))}[head]
    candidates=full if condition=='G1a' else truth
    pooled=np.zeros((len(truth),len(truth)+1),dtype=np.int64)
    for seed in audit.SEEDS:
        v=conf[f'{seed}/{condition}']['views'][head]
        require(v['truth_indices']==truth and v['candidate_indices']==candidates and v['collapsed_columns']==truth+['outside_truth_space'],'Confusion grid mismatch')
        r=np.asarray(v['rectangular']); c=np.asarray(v['collapsed']);
        require(r.shape==(len(truth),len(candidates)) and c.shape==pooled.shape and r.dtype.kind in 'iu' and c.dtype.kind in 'iu' and (r>=0).all() and (c>=0).all(),'Invalid confusion counts')
        outside=[j for j,i in enumerate(candidates) if i not in truth]
        expected=np.column_stack([r[:,[candidates.index(i) for i in truth]],r[:,outside].sum(1)])
        require(np.array_equal(c,expected) and (c.sum(1)>0).all(),'Collapsed confusion mismatch')
        pooled+=c
    return truth,pooled


def figure(conf,p,head):
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.grid':False}):
        fig,axes=plt.subplots(1,2,figsize=(11.8,6.1) if head=='joint' else (8.2,3.8),layout='constrained')
        try:
            for ax,condition in zip(axes,('G1a','G1b')):
                truth,counts=pool(conf,p,head,condition); labels=physical_labels(p,head,truth)
                im=ax.imshow(counts/counts.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues',aspect='equal',interpolation='nearest')
                sym={'alpha':r'$\alpha_s$','q0':r'$Q_0$ (GeV)','joint':r'($\alpha_s$, $Q_0$) [$Q_0$ in GeV]'}[head]
                ax.set_xlabel('Predicted '+sym);ax.set_ylabel('True '+sym);ax.set_title(condition)
                ax.set_xticks(range(len(labels)+1),labels+['Outside\nlegacy'],rotation=90 if head=='joint' else 0,fontsize=8 if head=='joint' else 9)
                ax.set_yticks(range(len(labels)),labels,fontsize=8 if head=='joint' else 9)
                if head=='joint':
                    nq=len(p['full']['q0'])
                    for k in range(1,len(truth)):
                        if truth[k]//nq!=truth[k-1]//nq:
                            ax.axhline(k-.5,color='0.55',lw=.65);ax.axvline(k-.5,color='0.55',lw=.65)
                ax.axvline(len(labels)-.5,color='0.45',lw=.65)
            fig.colorbar(im,ax=axes,label='Row-normalized frequency',shrink=.82)
            result={}
            for ext in ('pdf','png'):
                buf=io.BytesIO(); meta={'Creator':'ML-JET-Ext T06-02 v2','CreationDate':datetime(2000,1,1,tzinfo=timezone.utc),'ModDate':datetime(2000,1,1,tzinfo=timezone.utc)} if ext=='pdf' else {'Software':'ML-JET-Ext T06-02 v2'}
                fig.savefig(buf,format=ext,metadata=meta,dpi=300)
                result[f'figures/F06_confusion_{head}.{ext}']=buf.getvalue()
            return result
        finally:plt.close(fig)


def revise(original,conf,p,source_sha):
    require(len(original)==38,'Original reporting inventory mismatch')
    result=dict(original)
    for head in HEADS:result.update(figure(conf,p,head))
    report=original['reports/scientific_report.md'].decode('utf8')
    for head in HEADS:
        old=f'- **F06_confusion_{head}:** '+OLD_CAPTION
        require(report.count(old)==1,'Unexpected original figure caption')
        report=report.replace(old,f'- **F06_confusion_{head}:** '+CAPTIONS[head])
    result['reports/scientific_report.md']=report.encode('utf8')
    receipt=json.loads(original['reports/report_receipt.json']);receipt.update(reporting_version=2,original_report_manifest_sha256=REPORT_PIN,refinement_source_sha256=source_sha,refinement_matplotlib_version=matplotlib.__version__,refinement_numpy_version=np.__version__,scope='presentation_only_physical_confusion_labels',metrics_recomputed=False,checkpoint_deserialization=False,unchanged_artifacts=30)
    result['reports/report_receipt.json']=json_bytes(receipt)
    changed={k for k in original if original[k]!=result[k]}
    expected={f'figures/F06_confusion_{h}.{e}' for h in HEADS for e in ('pdf','png')}|{'reports/scientific_report.md','reports/report_receipt.json'}
    require(set(result)==set(original) and changed==expected,'Unexpected report changes')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True);g.add_argument('--apply',action='store_true');g.add_argument('--verify',action='store_true');parser.add_argument('--authorization',required=True);args=parser.parse_args()
    require(args.authorization==TOKEN,'Explicit Stage 2G.3 authorization required')
    root=audit.ROOT.resolve(strict=True)
    pbytes=checked_file(REPO,PROTOCOL_REL,PROTOCOL_SHA256).read_bytes();p=json.loads(pbytes)
    prod,_=audit.read_archive(inside(root,audit.PROD),audit.PIN,audit.FILES)
    ar,_=audit.read_archive(inside(root,audit.AUDIT),AUDIT_PIN)
    original,_=audit.read_archive(inside(root,audit.REPORT),REPORT_PIN)
    receipt=json.loads(ar['audit_receipt.json']); rr=json.loads(original['reports/report_receipt.json'])
    require(prod['provenance/protocol_v1.json']==pbytes and receipt['protocol_sha256']==PROTOCOL_SHA256,'Protocol mismatch')
    require(receipt['status']==rr['status']=='PASS' and receipt['production_manifest_sha256']==rr['production_manifest_sha256']==audit.PIN and rr['audit_manifest_sha256']==AUDIT_PIN,'Audit/report lineage mismatch')
    require(all(r['held_out_accessed'] is False and r['production_training_performed'] is False for r in (receipt,rr)),'Unexpected scope')
    sources={k:sha(checked_file(REPO,k,h)) for k,h in receipt['source_sha256'].items()}
    sources['tools/t06/report_inference_v2.py']=sha(checked_file(REPO,'tools/t06/report_inference_v2.py'))
    result=revise(original,json.loads(prod['confusion_matrices/confusion.json']),p,sources)
    for rel,pin in ((audit.PROD,audit.PIN),(audit.AUDIT,AUDIT_PIN),(audit.REPORT,REPORT_PIN)):audit.read_archive(inside(root,rel),pin)
    out=inside(root,TARGET);status=publish(out,result) if args.apply else 'VERIFIED';count=verify(out,result)
    print(json.dumps(dict(status=status,files_verified=count,unchanged_artifacts=30,revised_artifacts=8,output=str(out),checksum_manifest_sha256=sha(out/'SHA256SUMS'),held_out_accessed=False,production_training_performed=False,metrics_recomputed=False),indent=2,sort_keys=True))

if __name__=='__main__':main()
