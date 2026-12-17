import numpy as np
import pytest
from sklearn.metrics import f1_score, accuracy_score
from tools.t06.metrics import classification, evaluate, transitions, seed_summary
from tools.t06.reproduce_historical import compare


def test_asymmetric_f1():
    y=np.array([0,0,2,2]); p=np.array([0,1,2,1])
    m,rows,cm=classification(y,p,3,[0,2])
    assert m['accuracy']==m['micro_f1']==.5
    assert m['macro_f1']==pytest.approx(f1_score(y,p,labels=[0,2],average='macro'))
    assert m['weighted_f1']==pytest.approx(f1_score(y,p,labels=[0,2],average='weighted'))
    assert cm.sum()==4 and cm[:,1].sum()==2 and rows[1]['support']==0
    assert m['out_of_truth_space']==.5


def test_physical_distance_and_candidate_steps():
    out=evaluate(np.array([0]),np.array([0]),np.array([[0,-10,4]],np.float32),np.array([[4,0]],np.float32),[.2,.25,.3],[1.,1.5],[0,2],[0,1],[0,2],[0,1])
    m=out['metrics']; assert m['alpha_within1']==1
    assert m['alpha_physical_within1']==0 and m['alpha_physical_within2']==1
    assert m['alpha_mae_physical']==pytest.approx(.1)
    assert m['alpha_normalized_mae_physical']==pytest.approx(1/3)
    assert m['joint_top1_chance']==.25
    assert 'joint_top5' not in m and 'joint_top4' not in m


def test_transitions():
    assert transitions(np.array([True,False,False]),np.array([True,True,False]))==dict(correct_to_correct=1,correct_to_incorrect=0,incorrect_to_correct=1,incorrect_to_incorrect=1)
    with pytest.raises(ValueError):transitions(np.array([True]),np.array([False]))


def test_seed_statistics():
    assert seed_summary([1,2,3])=={'mean':2.,'sample_sd':1.}
    with pytest.raises(ValueError):seed_summary([1,2])


def test_compare_rejects_missing_and_nonfinite():
    assert compare({'a':1.},{'a':1.})['metrics_checked']==1
    for actual,expected in [({}, {'a':1}),({'a':float('nan')},{'a':1}),({'a':2},{'a':1})]:
        with pytest.raises(ValueError):compare(actual,expected)


def test_historical_full_space():
    from tools.t05_01.metrics import joint
    rng=np.random.default_rng(23); ya=np.repeat(np.arange(7),5); yq=np.tile(np.arange(5),7)
    a=rng.normal(size=(35,7)).astype('float32'); q=rng.normal(size=(35,5)).astype('float32')
    ref,classes,cm,pa,pq=joint(ya,yq,a,q)
    out=evaluate(ya,yq,a,q,[.2,.25,.3,.35,.4,.45,.5],[1,1.5,2,2.5,3],list(range(7)),list(range(5)),list(range(7)),list(range(5)))
    assert compare(out['metrics'],ref)['metrics_checked']==len(ref)
    for h in cm: assert np.array_equal(out['confusion'][h],cm[h])
