import json
import numpy as np
import pytest
from tools.t05_01.audit_provenance import load_cache,sha,indexed
from tools.t05_01.evaluate_cached import evaluate

def fixture(tmp_path,ids):
    p=tmp_path/'clip_joint.npz';n=len(ids)
    np.savez(p,sample_ids=np.array(ids),true_alpha=np.zeros(n,dtype=int),true_q0=np.zeros(n,dtype=int),alpha_logits=np.zeros((n,7)),q0_logits=np.zeros((n,5)))
    p.with_suffix('.json').write_text(json.dumps(dict(prediction_npz_sha256=sha(p),seed=42,role='clip_joint',split='val',inference_precision='bf16',sample_count=n)))
    return p

def test_cache(tmp_path):
    p=fixture(tmp_path,['a','b']);load_cache(p,42,'clip_joint',2)
    with p.open('ab') as f:f.write(b'bad')
    with pytest.raises(ValueError,match='checksum'):load_cache(p,42,'clip_joint',2)

def test_duplicate(tmp_path):
    p=fixture(tmp_path,['a','a'])
    with pytest.raises(ValueError,match='IDs'):load_cache(p,42,'clip_joint',2)

def test_output_guard(tmp_path):
    with pytest.raises(ValueError,match='Output must'):evaluate(tmp_path,tmp_path/'split',tmp_path/'output')

def test_duplicate_records():
    with pytest.raises(ValueError):indexed([{'seed':42},{'seed':42}],('seed',))
