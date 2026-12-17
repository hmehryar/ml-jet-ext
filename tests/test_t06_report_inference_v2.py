import copy
import json
import numpy as np
import pytest
from tools.t06 import report_inference_v2 as v
from tools.t06.common import REPO, PROTOCOL_REL, load
from tools.t06.production_archive import publish, verify

@pytest.fixture
def data():
    p=load(REPO/PROTOCOL_REL); conf={}
    for s in v.audit.SEEDS:
        for c in ('G1a','G1b'):
            views={}
            for h,t,n in [('alpha',[0,2,4],7),('q0',[0,1,2,3],5),('joint',[a*5+q for a in [0,2,4] for q in range(4)],35)]:
                candidates=list(range(n)) if c=='G1a' else t
                rect=np.ones((len(t),len(candidates)),dtype=int)
                for i,k in enumerate(t):rect[i,candidates.index(k)]+=5
                outside=[j for j,k in enumerate(candidates) if k not in t]
                coll=np.column_stack([rect[:,[candidates.index(k) for k in t]],rect[:,outside].sum(1)])
                views[h]=dict(truth_indices=t,candidate_indices=candidates,collapsed_columns=t+['outside_truth_space'],rectangular=rect.tolist(),collapsed=coll.tolist())
            conf[f'{s}/{c}']={'views':views}
    return p,conf

@pytest.mark.parametrize('head,indices,labels',[('alpha',[0,2,4],['0.20','0.30','0.40']),('q0',[0,1,2,3],['1.0','1.5','2.0','2.5']),('joint',[0,3,10,23],['(0.20, 1.0)','(0.20, 2.5)','(0.30, 1.0)','(0.40, 2.5)'])])
def test_labels(data,head,indices,labels):assert v.physical_labels(data[0],head,indices)==labels

@pytest.mark.parametrize('indices',[[35],[-1],[0,0],['0']])
def test_bad_labels(data,indices):
    with pytest.raises(ValueError):v.physical_labels(data[0],'joint',indices)

@pytest.mark.parametrize('head',v.HEADS)
def test_pool(data,head):
    p,conf=data
    for c in ('G1a','G1b'):
        t,m=v.pool(conf,p,head,c);assert np.array_equal(m,3*np.array(conf[f'42/{c}']['views'][head]['collapsed']))
        assert (m[:,-1]==0).all() if c=='G1b' else (m[:,-1]>0).all()


def test_tamper(data):
    p,conf=data;conf['42/G1a']['views']['joint']['collapsed'][0][0]+=1
    with pytest.raises(ValueError):v.pool(conf,p,'joint','G1a')


def test_revision(data,tmp_path):
    p,conf=data;original={f'tables/fixture{i}.csv':b'unchanged' for i in range(30)}
    original.update({f'figures/F06_confusion_{h}.{e}':b'old' for h in v.HEADS for e in ('pdf','png')})
    original['reports/scientific_report.md']='\n'.join(f'- **F06_confusion_{h}:** '+v.OLD_CAPTION for h in v.HEADS).encode()
    original['reports/report_receipt.json']=b'{}';before=copy.deepcopy(original)
    out=v.revise(original,conf,p,{});assert original==before and len(out)==38
    assert v.revise(original,conf,p,{})==out
    for k in out:
        if k.endswith('.pdf'):assert out[k].startswith(b'%PDF')
        if k.endswith('.png'):assert out[k].startswith(b'\x89PNG')
    assert publish(tmp_path/'v2',out)=='PUBLISHED';assert verify(tmp_path/'v2',out)==38;assert publish(tmp_path/'v2',out)=='ALREADY_IDENTICAL'
