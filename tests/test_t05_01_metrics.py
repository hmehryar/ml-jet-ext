import numpy as np
import pytest
from tools.t05_01.metrics import classification,head,joint,cross_entropy,ranking,ALPHA,Q0
from tools.t05_01.evaluate_cached import summarize,paired

@pytest.mark.parametrize('p', [[0,1,2],[1,2,0],[0,0,0]])
def test_classification(p):
    m,rows,cm=classification(np.arange(3),np.array(p),3)
    assert m['macro_f1']==pytest.approx(m['weighted_f1'])
    assert m['micro_f1']==pytest.approx(m['accuracy'])
    assert cm.sum()==3 and len(rows)==3

def test_missing_class():
    m,r,_=classification(np.array([0,0,1]),np.array([0,0,0]),3)
    assert r[2]['support']==r[2]['f1']==0
    assert m['macro_f1']!=m['weighted_f1']

def test_ties():
    assert ranking(np.array([0,1]),np.zeros((2,5)))['top1']==.5

def test_losses():
    assert cross_entropy(np.array([0,1]),np.zeros((2,2)))==pytest.approx(np.log(2))
    assert cross_entropy(np.array([1]),np.array([[10000.,-10000.]]))==20000
    assert cross_entropy(np.array([0]),np.array([[10000.,-10000.]]))==0

def test_joint():
    a=np.repeat(np.arange(7),5);q=np.tile(np.arange(5),7)
    m,classes,cms,pa,pq=joint(a,q,np.eye(7)[a]*10,np.eye(5)[q]*10)
    assert m['joint_accuracy']==m['joint_macro_f1']==m['joint_within0']==1
    assert m['joint_nll']==pytest.approx(m['alpha_ce']+m['q0_ce'])
    assert np.array_equal(cms['joint'],np.eye(35))
    assert len(classes['joint'])==35

def test_physical():
    m,*_=head(np.array([0,2]),np.eye(7)[[2,2]],ALPHA)
    assert m['mae_class_steps']==1
    assert m['rmse_class_steps']==pytest.approx(np.sqrt(2))
    assert m['mae_physical']==pytest.approx(.05)
    assert m['normalized_mae_physical']==pytest.approx(1/6)
    assert m['within1']==.5 and m['within2']==1

@pytest.mark.parametrize('y,x',[(np.array([7]),np.zeros((1,7))),(np.array([0.]),np.zeros((1,7))),(np.array([0]),np.full((1,7),np.nan)),(np.array([0]),np.zeros((1,5)))])
def test_invalid(y,x):
    with pytest.raises(ValueError):head(y,x,ALPHA)

def test_summary():
    s=summarize([dict(system='a',seed=i,x=v) for i,v in enumerate([1,2,3])],('system',))[0]
    assert s['x_mean']==2 and s['x_sd']==1 and s['x_n']==3

def test_pairing():
    rows=[dict(system='CLIP joint',seed=42,n=1,x=.2),dict(system='other',seed=42,n=1,x=.3)]
    assert paired(rows)[0]['x']==pytest.approx(.1)

def test_loss_reference():
    from scipy.special import logsumexp
    rng=np.random.default_rng(42); x=rng.normal(size=(50,7))*20; y=rng.integers(0,7,size=50)
    assert cross_entropy(y,x)==pytest.approx(np.mean(logsumexp(x,axis=1)-x[np.arange(50),y]),abs=1e-12)
