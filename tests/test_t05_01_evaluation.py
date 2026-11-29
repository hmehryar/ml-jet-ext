"""Regression against historical evaluator when installed in the repository."""
import numpy as np
import pytest
from tools.t05_01.metrics import joint

def test_historical_metrics():
    historical=pytest.importorskip('tools.t04_11.evaluate_cached')
    rng=np.random.default_rng(42)
    a=rng.integers(-10,11,size=(1400,7)).astype(np.float32);q=rng.integers(-10,11,size=(1400,5)).astype(np.float32)
    ya=np.repeat(np.arange(7),200);yq=np.tile(np.repeat(np.arange(5),40),7)
    old,_=historical.compute_metrics(a,q,ya,yq)
    new,*_=joint(ya,yq,a,q)
    assert len(old)==28
    for k,v in old.items():assert new[k]==pytest.approx(v,abs=1e-12,rel=0)
