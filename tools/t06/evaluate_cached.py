"""Pure all-condition engine. Live restricted evaluation is intentionally not exposed here."""
import numpy as np
from .metrics import evaluate, transitions, seed_summary
from .restricted_inference import condition_grid


def evaluate_conditions(cache, protocol, device='cpu', overlap_by_id=None):
    """Evaluate an in-memory validated cache; caller owns provenance and authorization.

    No file I/O. G1a and G1b are aliases, not duplicate evaluations.
    """
    a,q=cache['alpha_logits'],cache['q0_logits']
    ya,yq=cache['true_alpha'],cache['true_q0']
    ids=np.asarray(cache['sample_ids'])
    if ids.ndim!=1 or len(ids)!=len(ya) or len(set(ids.tolist()))!=len(ids):raise ValueError('Invalid sample IDs')
    av,qv=protocol['full']['alpha'],protocol['full']['q0']
    fa,fq=list(range(len(av))),list(range(len(qv)))
    la,lq=protocol['factor_alpha']['legacy'],protocol['factor_q0']['legacy']
    keep=np.isin(ya,la)&np.isin(yq,lq)
    if not keep.any():raise ValueError('Empty legacy subset')
    norm=protocol['evaluation']['normalization']; norm=(norm['alpha'],norm['q0'])
    def run(mask,ai,qi,ta,tq):
        out=evaluate(ya[mask],yq[mask],a[mask],q[mask],av,qv,ai,qi,ta,tq,device,norm)
        out['samples']['sample_ids']=ids[mask]
        return out
    out={'G0':run(np.ones(len(ids),bool),fa,fq,fa,fq)}
    for an,qn,ai,qi in condition_grid(protocol):
        key='G1a' if (an,qn)==('full','full') else 'G1b' if (an,qn)==('legacy','legacy') else f'factor_{an}_{qn}'
        out[key]=run(keep,ai,qi,la,lq)
    baseline=out['G1a']['samples']
    for name,value in out.items():
        if name=='G0':continue
        s=value['samples']
        if not np.array_equal(s['sample_ids'],baseline['sample_ids']):raise ValueError('Paired sample identity mismatch')
        value['transitions_vs_G1a']={}
        for h in ('alpha','q0'):
            value['transitions_vs_G1a'][h]=transitions(baseline['pred_'+h]==baseline['true_'+h],s['pred_'+h]==s['true_'+h])
        value['transitions_vs_G1a']['joint']=transitions(baseline['joint_correct'],s['joint_correct'])
        if overlap_by_id is not None:
            value['source_overlap_diagnostics']=source_diagnostics(s,overlap_by_id)
    return out


def source_diagnostics(samples, overlap_by_id):
    """Descriptive only: within-configuration overlap from the T06-01 audit.

    overlap_by_id maps each legacy validation sample ID to its shared source
    occurrence count. Reject mismatched IDs; never impute an absent count.
    """
    ids=samples['sample_ids'].tolist()
    if len(set(ids))!=len(ids) or set(ids)!=set(overlap_by_id):raise ValueError('Source-overlap identity mismatch')
    counts=[overlap_by_id[i] for i in ids]
    if any(not isinstance(v,(int,np.integer)) or isinstance(v,(bool,np.bool_)) or not 0<=v<=500 for v in counts):raise ValueError('Invalid overlap counts')
    counts=np.asarray(counts);a=samples['true_alpha'];q=samples['true_q0']
    def row(mask):
        n=int(mask.sum())
        return dict(n=n,affected=int((counts[mask]>0).sum()),shared_source_occurrences=int(counts[mask].sum()),
                    joint_accuracy=float(samples['joint_correct'][mask].mean()) if n else None,
                    alpha_accuracy=float((samples['pred_alpha'][mask]==a[mask]).mean()) if n else None,
                    q0_accuracy=float((samples['pred_q0'][mask]==q[mask]).mean()) if n else None,
                    alpha_mae=float(samples['alpha_error'][mask].mean()) if n else None,
                    q0_mae=float(samples['q0_error'][mask].mean()) if n else None)
    return dict(scope='within_configuration_descriptive_only',no_detected_overlap=row(counts==0),
                affected=row(counts>0),by_configuration=[dict(alpha_index=int(i),q0_index=int(j),**row((a==i)&(q==j))) for i,j in sorted(set(zip(a.tolist(),q.tolist())))])


def summarize(by_seed):
    if set(by_seed)!={42,123,2026}:raise ValueError('Unexpected seed set')
    seeds=(42,123,2026); names=set(by_seed[42]); summary={}; paired={}
    for s in seeds:
        if set(by_seed[s])!=names:raise ValueError('Condition mismatch')
    for name in sorted(names):
        rows=[by_seed[s][name] for s in seeds]
        ids=rows[0]['samples']['sample_ids']
        if any(not np.array_equal(ids,r['samples']['sample_ids']) for r in rows):raise ValueError('Cross-seed identity mismatch')
        keys=set(rows[0]['metrics'])
        if any(set(r['metrics'])!=keys for r in rows):raise ValueError('Metric schema mismatch')
        summary[name]={k:seed_summary([r['metrics'][k] for r in rows]) for k in sorted(keys)}
    for lhs,rhs in [('G1a','G0'),('G1b','G1a')]+[(n,'G1a') for n in sorted(names) if n.startswith('factor_')]:
        keys=set.intersection(*(set(by_seed[s][g]['metrics']) for s in seeds for g in (lhs,rhs)))
        paired[lhs+'-'+rhs]={k:dict(seed_summary([by_seed[s][lhs]['metrics'][k]-by_seed[s][rhs]['metrics'][k] for s in seeds]),
                                    seed_values={str(s):by_seed[s][lhs]['metrics'][k]-by_seed[s][rhs]['metrics'][k] for s in seeds})
                              for k in sorted(keys)}
    # Factorial effect estimates on the identical legacy validation subset.
    # A positive interaction means the combined restriction effect exceeds the
    # sum of the two individual restriction effects for that metric.
    def key(a,q):
        return 'G1a' if (a,q)==('full','full') else 'G1b' if (a,q)==('legacy','legacy') else f'factor_{a}_{q}'
    effects={}
    def contrast(name, terms):
        groups=[(key(a,q),w) for a,q,w in terms]
        shared=set.intersection(*(set(by_seed[s][g]['metrics']) for s in seeds for g,_ in groups))
        # Exclude chance constants and grid-dependent class steps from effects.
        shared={k for k in shared if not k.endswith('_chance') and 'class_steps' not in k
                and not any(k.endswith('_within'+str(i)) and 'physical_within' not in k for i in (0,1,2))}
        effects[name]={k:dict(seed_summary([sum(w*by_seed[s][g]['metrics'][k] for g,w in groups) for s in seeds]),
                              seed_values={str(s):sum(w*by_seed[s][g]['metrics'][k] for g,w in groups) for s in seeds}) for k in sorted(shared)}
    for q in ('full','legacy'):
        contrast('alpha_range_at_q_'+q,[('range',q,1),('full',q,-1)])
        contrast('alpha_spacing_at_q_'+q,[('spacing',q,1),('full',q,-1)])
        contrast('alpha_range_spacing_interaction_at_q_'+q,[('legacy',q,1),('range',q,-1),('spacing',q,-1),('full',q,1)])
    for a in ('full','range','spacing','legacy'):
        contrast('q_range_at_alpha_'+a,[(a,'legacy',1),(a,'full',-1)])
    for a in ('range','spacing','legacy'):
        contrast('alpha_'+a+'_q_range_interaction',[(a,'legacy',1),(a,'full',-1),('full','legacy',-1),('full','full',1)])
    contrast('three_way_interaction',[('legacy','legacy',1),('range','legacy',-1),('spacing','legacy',-1),('full','legacy',1),('legacy','full',-1),('range','full',1),('spacing','full',1),('full','full',-1)])
    return dict(summary=summary,paired=paired,factorial_effects=effects)


if __name__=='__main__':
    raise SystemExit('Live restricted evaluation is not authorized in the Stages 2A–2D patch.')
