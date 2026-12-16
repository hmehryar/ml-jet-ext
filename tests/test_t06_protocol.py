import copy
import json
from pathlib import Path
import pytest
from tools.t06 import common


def test_frozen_protocol(monkeypatch):
    monkeypatch.setattr(common, 'git', lambda *args: b'')
    p = common.protocol()
    assert p['training']['strategy'] == 'S4'
    assert p['training']['pretrained'] is False
    assert p['training']['loss']['normalization'] == {'alpha':.3,'q0':2.}
    assert p['training']['batch_size'] == 8
    assert p['training']['seeds'] == [42,123,2026]
    assert len(p['factor_alpha'])*len(p['factor_q0']) == 8
    assert p['authorization']['held_out_access'] is False
    assert p['authorization']['production_training'] is False
    assert p['authorization']['restricted_inference'] is False


def test_protocol_tamper(tmp_path):
    path=tmp_path/common.PROTOCOL_REL; path.parent.mkdir(parents=True)
    path.write_bytes((common.REPO/common.PROTOCOL_REL).read_bytes()+b' ')
    with pytest.raises(ValueError, match='SHA256 mismatch'): common.protocol(tmp_path)


def test_frozen_source_drift(monkeypatch):
    monkeypatch.setattr(common,'git',lambda *args: b'models/moment_vlm.py\n' if 'diff' in args else b'')
    with pytest.raises(ValueError,match='Frozen historical source changed'): common.protocol()


def test_mapping_roundtrip():
    p=common.load(common.REPO/common.PROTOCOL_REL); m=common.mapping(p)
    assert m['alpha_legacy_to_full']==[0,2,4]
    assert m['q0_legacy_to_full']==[0,1,2,3]
    assert m['joint_legacy_to_full']==[0,1,2,3,10,11,12,13,20,21,22,23]
    for h in ('alpha','q0'):
        for i,j in enumerate(m[h+'_legacy_to_full']):
            assert m[h+'_full_to_legacy'][str(j)]==i
            assert p['full'][h][j]==p['legacy'][h][i]


@pytest.mark.parametrize('name',['test','heldout','../val','VAL',''])
def test_split_refusal(tmp_path,name):
    with pytest.raises(ValueError,match='Unauthorized split'): common.split_file(tmp_path,name)


@pytest.mark.parametrize('name',['../file','/absolute','a/../b','a//b','a/./b','a\\b','a\n',''])
def test_path_refusal(name):
    with pytest.raises(ValueError): common.relative(name)


def test_symlink_refusal(tmp_path):
    root=tmp_path/'root'; root.mkdir(); outside=tmp_path/'outside'; outside.write_text('x')
    (root/'link').symlink_to(outside)
    with pytest.raises(ValueError, match='Symlink refused'): common.inside(root,'link')
