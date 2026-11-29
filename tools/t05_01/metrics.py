"""CPU metrics; explicit labels and seed-wise statistics."""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, f1_score

ALPHA = np.array([.20,.25,.30,.35,.40,.45,.50])
Q0 = np.array([1.,1.5,2.,2.5,3.])

def require(condition, message):
    if not condition:
        raise ValueError(message)

def validate(y, logits, c):
    y, logits = np.asarray(y), np.asarray(logits)
    require(y.ndim == 1 and y.size > 0 and y.dtype.kind in 'iu', 'Invalid labels')
    require(np.all((y >= 0) & (y < c)), 'Label range')
    require(logits.shape == (len(y), c) and logits.dtype.kind == 'f' and np.isfinite(logits).all(), 'Invalid logits')
    return y.astype(np.int64), logits

def classification(y, p, c):
    labels = np.arange(c)
    cm = confusion_matrix(y,p,labels=labels)
    support = cm.sum(1)
    tp = cm.diagonal()
    def div(a,b):
        return np.divide(a,b,out=np.zeros(c,dtype=float),where=b!=0)
    precision, recall = div(tp,cm.sum(0)), div(tp,support)
    f1 = div(2*tp,support+cm.sum(0))
    ref = precision_recall_fscore_support(y,p,labels=labels,zero_division=0)
    for a,b in zip((precision,recall,f1,support),ref):
        require(np.allclose(a,b,atol=1e-12,rtol=0),'sklearn class metric mismatch')
    m = dict(accuracy=float(tp.sum()/support.sum()),macro_f1=float(f1.mean()),weighted_f1=float(np.average(f1,weights=support)),micro_f1=float(tp.sum()/support.sum()),macro_recall=float(recall.mean()))
    for avg in ('macro','weighted','micro'):
        require(np.isclose(m[avg+'_f1'],f1_score(y,p,labels=labels,average=avg,zero_division=0),atol=1e-12,rtol=0),'sklearn F1 mismatch')
    if np.all(support==support[0]):
        require(np.isclose(m['macro_f1'],m['weighted_f1']) and np.isclose(m['macro_recall'],m['accuracy']),'Balanced metric invariant')
    rows = [dict(class_index=i,precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])) for i in range(c)]
    return m, rows, cm

def ranking(y, scores):
    order=np.argsort(-scores,axis=1,kind='stable')
    return {f'top{k}':float(np.mean(np.any(order[:,:k]==y[:,None],axis=1))) for k in (1,2,3,5) if k<=scores.shape[1]}

def cross_entropy(y, logits):
    y,x=validate(y,logits,logits.shape[1]); x=x.astype(np.float64)
    x=x-x.max(1,keepdims=True)
    return float(np.mean(np.log(np.exp(x).sum(1))-x[np.arange(len(y)),y]))

def head(y, logits, values):
    y,x=validate(y,logits,len(values)); p=x.argmax(1)
    m,rows,cm=classification(y,p,len(values)); m.update(ranking(y,x))
    d=np.abs(p-y); e=np.abs(values[p]-values[y]); span=float(values[-1]-values[0])
    m.update({f'within{k}':float(np.mean(d<=k)) for k in (0,1,2)})
    m.update(mae_class_steps=float(d.mean()),rmse_class_steps=float(np.sqrt(np.mean(d*d))),mae_physical=float(e.mean()),rmse_physical=float(np.sqrt(np.mean(e*e))),ce=cross_entropy(y,x))
    for k in ('mae','rmse'): m[f'normalized_{k}_physical']=m[f'{k}_physical']/span
    return m,rows,cm,p

def joint(ya,yq,a,q):
    am,ar,ac,pa=head(ya,a,ALPHA); qm,qr,qc,pq=head(yq,q,Q0)
    ya=np.asarray(ya,dtype=np.int64); yq=np.asarray(yq,dtype=np.int64)
    y=ya*5+yq; p=pa*5+pq
    jm,jr,jc=classification(y,p,35)
    scores=(a[:,:,None]+q[:,None,:]).reshape(len(y),35)
    require(np.isfinite(scores).all(),'Nonfinite joint scores')
    jm.update(ranking(y,scores)); jm.update({f'within{k}':float(np.mean((np.abs(pa-ya)<=k)&(np.abs(pq-yq)<=k))) for k in (0,1,2)})
    require(abs(jm['top1']-jm['accuracy'])<1e-12,'Historical joint top1 mismatch')
    jm['nll']=am['ce']+qm['ce']
    metrics={f'{h}_{k}':v for h,m in [('alpha',am),('q0',qm),('joint',jm)] for k,v in m.items()}
    return metrics,{'alpha':ar,'q0':qr,'joint':jr},{'alpha':ac,'q0':qc,'joint':jc},pa,pq
