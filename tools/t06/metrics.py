"""Global-index metrics for asymmetric target and prediction spaces."""
import numpy as np
from .restricted_inference import rank_logits


def classification(y, p, n, retained):
    y,p=np.asarray(y),np.asarray(p)
    if type(n) is not int or n<1 or not len(retained) or list(retained)!=sorted(set(retained)) or any(not 0<=i<n for i in retained):
        raise ValueError('Invalid retained truth grid')
    if (y.ndim != 1 or y.shape != p.shape or not y.size or y.dtype.kind not in 'iu'
        or p.dtype.kind not in 'iu' or not np.isin(y,retained).all()
        or not ((p>=0)&(p<n)).all()): raise ValueError('Invalid classification identities')
    cm=np.bincount(y*n+p,minlength=n*n).reshape(n,n)
    s=cm.sum(1); t=cm.diagonal(); c=cm.sum(0)
    def div(a,b): return np.divide(a,b,out=np.zeros(n,float),where=b!=0)
    pr,re,f=div(t,c),div(t,s),div(2*t,s+c)
    acc=float(t.sum()/len(y))
    m=dict(accuracy=acc,macro_f1=float(f[retained].mean()),weighted_f1=float(np.average(f,weights=s)),
           micro_f1=acc,macro_recall=float(re[retained].mean()),out_of_truth_space=float(np.mean(~np.isin(p,retained))))
    rows=[dict(class_index=i,precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i]),
               predicted=int(c[i]),retained_truth=i in retained) for i in range(n)]
    return m,rows,cm


def evaluate(ya,yq,a,q,alpha_values,q0_values,ai,qi,ta,tq,device='cpu',normalization=(.3,2.)):
    """Return scalar metrics, per-class records, full-index confusions and sample arrays.

    ta/tq define truth classes for macro metrics. ai/qi define candidate classes.
    Class-step errors use the active candidate grid, physical errors use global values.
    """
    ya,yq=np.asarray(ya),np.asarray(yq); a,q=np.asarray(a),np.asarray(q)
    av,qv=np.asarray(alpha_values,float),np.asarray(q0_values,float)
    if (a.shape!=(len(ya),len(av)) or q.shape!=(len(ya),len(qv)) or ya.shape!=yq.shape
        or ya.ndim!=1 or ya.dtype.kind not in 'iu' or yq.dtype.kind not in 'iu'
        or not set(ta)<=set(ai) or not set(tq)<=set(qi) or not np.isin(ya,ta).all() or not np.isin(yq,tq).all()
        or not np.isfinite(av).all() or not np.isfinite(qv).all() or not (np.diff(av)>0).all() or not (np.diff(qv)>0).all()
        or not all(np.isfinite(x) and x>0 for x in normalization)):
        raise ValueError('Invalid grids, targets or normalization')
    r=rank_logits(a,q,ai,qi,device); nq=len(qv)
    # Historical marginal argmax and joint ranking must agree at Top-1.
    pa,pq=r['alpha_order'][:,0],r['q0_order'][:,0]
    py=pa*nq+pq; y=ya*nq+yq
    if not np.array_equal(py,r['joint_order'][:,0]):
        raise ValueError('Joint/marginal Top-1 disagreement (float32 rounded tie)')
    result={}; classes={}; conf={}; distances=[]; physical=[]
    for h,yt,pt,order,values,candidates,truth,denom in (
        ('alpha',ya,pa,r['alpha_order'],av,ai,ta,normalization[0]),
        ('q0',yq,pq,r['q0_order'],qv,qi,tq,normalization[1])):
        m,classes[h],cm=classification(yt,pt,len(values),truth); conf[h]=cm.tolist()
        loc=np.full(len(values),-1);loc[candidates]=np.arange(len(candidates))
        d=np.abs(loc[pt]-loc[yt]); e=np.abs(values[pt]-values[yt]); distances.append(d);physical.append(e)
        m.update(mae_class_steps=float(d.mean()),rmse_class_steps=float(np.sqrt(np.mean(d*d))),
                 mae_physical=float(e.mean()),rmse_physical=float(np.sqrt(np.mean(e*e))))
        for k in ('mae','rmse'): m['normalized_'+k+'_physical']=m[k+'_physical']/denom
        m['ce']=float(-r[h+'_logp'][np.arange(len(yt)),loc[yt]].mean())
        for k in (0,1,2): m[f'within{k}']=float(np.mean(d<=k))
        for k,tol in enumerate((.05,.1) if h=='alpha' else (.5,1.),1): m[f'physical_within{k}']=float(np.mean(e<=tol+1e-12))
        add_rank(m,yt,order)
        m['excluded_probability_mass']=float(r[h+'_excluded'].mean())
        result.update({h+'_'+k:v for k,v in m.items()})
    jt=[i*nq+j for i in ta for j in tq]; jc=[i*nq+j for i in ai for j in qi]
    m,classes['joint'],cm=classification(y,py,len(av)*nq,jt); conf['joint']=cm.tolist()
    add_rank(m,y,r['joint_order'])
    for k in (0,1,2): m[f'within{k}']=float(np.mean((distances[0]<=k)&(distances[1]<=k)))
    for k,(at,qt) in enumerate(((.05,.5),(.1,1.)),1):m[f'physical_within{k}']=float(np.mean((physical[0]<=at+1e-12)&(physical[1]<=qt+1e-12)))
    m['nll']=result['alpha_ce']+result['q0_ce'];m['excluded_probability_mass']=float(r['joint_excluded'].mean())
    result.update({'joint_'+k:v for k,v in m.items()})
    samples=dict(true_alpha=ya,true_q0=yq,pred_alpha=pa,pred_q0=pq,joint_correct=py==y,
                 alpha_error=physical[0],q0_error=physical[1],joint_order=r['joint_order'],
                 alpha_excluded=r['alpha_excluded'],q0_excluded=r['q0_excluded'],joint_excluded=r['joint_excluded'])
    # The full-index matrices retain out-of-space errors. Rectangular and
    # collapsed matrices are labelled projections of the same counts.
    views={}
    for h,truth,candidates in (('alpha',ta,ai),('q0',tq,qi),('joint',jt,jc)):
        cm=np.asarray(conf[h]); outside=[i for i in candidates if i not in truth]
        rect=cm[np.ix_(truth,candidates)]
        collapsed=np.column_stack((cm[np.ix_(truth,truth)],cm[np.ix_(truth,outside)].sum(1)))
        if rect.sum()!=len(ya) or collapsed.sum()!=len(ya):raise ValueError('Confusion support mismatch')
        views[h]=dict(truth_indices=list(truth),candidate_indices=list(candidates),rectangular=rect.tolist(),
                      collapsed_columns=list(truth)+['outside_truth_space'],collapsed=collapsed.tolist())
    return dict(metrics=result,per_class=classes,confusion=conf,confusion_views=views,samples=samples,
                candidate_joint=jc,truth_joint=jt)


def add_rank(m,y,order):
    c=order.shape[1]
    for k in (1,2,3,5):
        if k>c: continue
        acc=float(np.mean(np.any(order[:,:k]==y[:,None],axis=1))); chance=k/c
        m[f'top{k}']=acc;m[f'top{k}_chance']=chance
        if chance<1: m[f'top{k}_chance_adjusted']=(acc-chance)/(1-chance)


def transitions(before,after):
    a,b=np.asarray(before),np.asarray(after)
    if a.dtype!=bool or b.dtype!=bool or a.shape!=b.shape or a.ndim!=1 or not a.size: raise ValueError('Invalid paired correctness')
    out=dict(correct_to_correct=int((a&b).sum()),correct_to_incorrect=int((a&~b).sum()),
             incorrect_to_correct=int((~a&b).sum()),incorrect_to_incorrect=int((~a&~b).sum()))
    if out['correct_to_incorrect']:raise ValueError('Nested restriction invalidated a correct prediction')
    return out


def seed_summary(values):
    x=np.asarray(values,float)
    if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('Expected three finite seed values')
    return dict(mean=float(x.mean()),sample_sd=float(x.std(ddof=1)))
