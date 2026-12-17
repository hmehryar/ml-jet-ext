import numpy as np
import pytest
import torch
from tools.t06.restricted_inference import rank_logits


def inputs():
    rng=np.random.default_rng(123)
    a=rng.integers(-8,9,(64,7)).astype('float32');q=rng.integers(-8,9,(64,5)).astype('float32')
    return a,q

@pytest.mark.parametrize('ai,qi',[(list(range(7)),list(range(5))),([0,2,4],[0,1,2,3]),([0,2,4,6],[0,1,2,3,4])])
def test_numpy_reference(ai,qi):
    a,q=inputs(); r=rank_logits(a,q,ai,qi)
    ids=np.array([i*5+j for i in ai for j in qi]);z=(a[:,ai,None]+q[:,None,qi]).reshape(len(a),-1)
    assert np.array_equal(r['joint_order'],ids[np.argsort(-z,axis=1,kind='stable')])
    assert np.array_equal(r['alpha_order'],np.array(ai)[np.argsort(-a[:,ai],axis=1,kind='stable')])
    for h,x,i in [('alpha',a,ai),('q0',q,qi)]:
        z=x.astype(float); z-=z.max(1,keepdims=True); p=np.exp(z);p/=p.sum(1,keepdims=True)
        assert np.allclose(r[h+'_excluded'],1-p[:,i].sum(1),atol=1e-12,rtol=0)
        assert np.allclose(np.exp(r[h+'_logp']),p[:,i]/p[:,i].sum(1,keepdims=True),atol=1e-12,rtol=0)

@pytest.mark.parametrize('ai',[[],[2,0],[0,0],[7],[-1]])
def test_invalid_candidates(ai):
    a,q=inputs()
    with pytest.raises(ValueError):rank_logits(a,q,ai,[0])


def test_nonfinite():
    a,q=inputs();a[0,0]=np.nan
    with pytest.raises(ValueError):rank_logits(a,q,[0],[0])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_parity():
    a,q=inputs()
    for ai in (list(range(7)),[0,1,2,3,4],[0,2,4,6],[0,2,4]):
        for qi in (list(range(5)),[0,1,2,3]):
            x=rank_logits(a,q,ai,qi,'cpu'); y=rank_logits(a,q,ai,qi,'cuda')
            for k in x:
                if x[k].dtype.kind in 'iu':assert np.array_equal(x[k],y[k])
                else:assert np.allclose(x[k],y[k],atol=1e-10,rtol=0)
