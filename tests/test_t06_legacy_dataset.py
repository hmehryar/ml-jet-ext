import copy
import csv
import io
from itertools import product
from pathlib import Path
import pytest
from tools.t06 import common, dataset
from tools.t06.prepare_legacy_dataset import expected_files, publish, verify_output


@pytest.fixture
def synthetic(tmp_path):
    p=common.load(common.REPO/common.PROTOCOL_REL)
    p['split_support']={'train':2,'val':1}; p['source_count']=3; p['aggregate_bytes']=8
    root=tmp_path/'dataset'; (root/'splits').mkdir(parents=True)
    for split in common.SPLITS:
        with (root/'splits'/f'{split}.csv').open('w',newline='') as f:
            w=dataset.writer(f); w.writeheader()
            for i,(a,q) in enumerate(product(p['full']['alpha'],p['full']['q0'])):
                cfg=f'cfg{i:02d}'; (root/cfg).mkdir(exist_ok=True)
                for j in range(p['split_support'][split]):
                    agg=f'{cfg}/{split}{j}.npy'; (root/agg).write_bytes(b'12345678')
                    src=[f'{cfg}/src/{split}{j}_{k}' for k in range(3)]
                    if split=='val' and i==0: src[0]=f'{cfg}/src/train0_0'
                    w.writerow(dict(agg_file_path=agg,alpha=a,q0=q,config=cfg,source_file_paths='|'.join(src)))
        p['split_hashes'][split]=common.sha(root/'splits'/f'{split}.csv')
    p['expected_overlap']={'train_unique':72,'val_unique':36,'shared_unique':1,
                           'val_affected_aggregates':1,'val_shared_source_occurrences':1,
                           'val_total_source_occurrences':36}
    return root,p


def update(root,p,split,modify):
    path=root/'splits'/f'{split}.csv'; rs=list(dataset.rows(path)); modify(rs)
    with path.open('w',newline='') as f:
        w=dataset.writer(f); w.writeheader(); w.writerows(rs)
    p['split_hashes'][split]=common.sha(path)


def test_filter_balance_order_and_provenance(synthetic):
    root,p=synthetic; report,labels,legacy,overlap,samples,hashes=dataset.audit_dataset(root,p)
    assert len(labels['train'])==70 and len(labels['val'])==35
    assert len(legacy['train'])==24 and len(legacy['val'])==12
    assert report['overlap']==p['expected_overlap'] and len(overlap)==len(samples)==12
    assert sum(r['shared_source_occurrences'] for r in samples)==1
    for split in common.SPLITS:
        sink=io.StringIO(newline=''); dataset.write_filtered(root,p,split,sink)
        assert common.digest(sink.getvalue().encode())==hashes[split]
        got=list(csv.DictReader(io.StringIO(sink.getvalue())))
        original=list(dataset.rows(root/'splits'/f'{split}.csv'))
        assert got==[r for r in original if r['agg_file_path'] in legacy[split]]


def test_original_hash_mismatch(synthetic):
    root,p=synthetic; (root/'splits/train.csv').open('a').write('\n')
    with pytest.raises(ValueError,match='SHA256 mismatch'): dataset.audit_dataset(root,p)


def test_duplicate_aggregate(synthetic):
    root,p=synthetic; update(root,p,'train',lambda r:r[1].update(agg_file_path=r[0]['agg_file_path']))
    with pytest.raises(ValueError,match='Duplicate aggregate identity'): dataset.audit_dataset(root,p)


def test_cross_split_group(synthetic):
    root,p=synthetic; first=next(dataset.rows(root/'splits/train.csv'))
    update(root,p,'val',lambda r:r[0].update(source_file_paths=first['source_file_paths']))
    with pytest.raises(ValueError,match='Cross-split complete source group overlap'): dataset.audit_dataset(root,p)


def test_repeated_source(synthetic):
    root,p=synthetic; update(root,p,'train',lambda r:r[0].update(source_file_paths='x|x|y'))
    with pytest.raises(ValueError,match='Invalid source count'): dataset.audit_dataset(root,p)


def test_bad_label(synthetic):
    root,p=synthetic; update(root,p,'train',lambda r:r[0].update(alpha='0.99'))
    with pytest.raises(ValueError,match='Unknown physical class'): dataset.audit_dataset(root,p)


def test_unsafe_aggregate(synthetic):
    root,p=synthetic; update(root,p,'train',lambda r:r[0].update(agg_file_path='../x'))
    with pytest.raises(ValueError,match='Unsafe relative path'): dataset.audit_dataset(root,p)


def test_missing_aggregate(synthetic):
    root,p=synthetic; (root/'cfg00/train0.npy').unlink()
    with pytest.raises(ValueError,match='Aggregate unavailable'): dataset.audit_dataset(root,p)


def test_symlink_aggregate(synthetic,tmp_path):
    root,p=synthetic; file=root/'cfg00/train0.npy'; file.unlink(); target=tmp_path/'external'; target.write_bytes(b'12345678'); file.symlink_to(target)
    with pytest.raises(ValueError,match='Symlink refused'): dataset.audit_dataset(root,p)


def test_publish_idempotency_and_tampering(synthetic,tmp_path):
    root,p=synthetic; report,_,_,overlap,samples,hashes=dataset.audit_dataset(root,p)
    raw,expected,sums=expected_files(common.REPO,p,report,overlap,samples,hashes)
    out=tmp_path/'output'/'t06_01_protocol'
    assert publish(out,root,p,raw,expected,sums)=='PUBLISHED'
    verify_output(out,expected,sums)
    before={x: (out/x).stat().st_mtime_ns for x in expected}
    assert publish(out,root,p,raw,expected,sums)=='ALREADY_IDENTICAL'
    assert before=={x:(out/x).stat().st_mtime_ns for x in expected}
    (out/'class_mapping.json').write_text('{}')
    with pytest.raises(ValueError,match='Output checksum mismatch'): publish(out,root,p,raw,expected,sums)
    assert (out/'class_mapping.json').read_text()=='{}'


def test_output_conflict(synthetic,tmp_path):
    root,p=synthetic; report,_,_,overlap,samples,hashes=dataset.audit_dataset(root,p)
    raw,expected,sums=expected_files(common.REPO,p,report,overlap,samples,hashes)
    out=tmp_path/'output'; out.mkdir(); (out/'unrelated').write_text('keep')
    with pytest.raises(ValueError,match='Unexpected output files'): publish(out,root,p,raw,expected,sums)
    assert (out/'unrelated').read_text()=='keep'


def test_staged_failure_does_not_publish(synthetic,tmp_path,monkeypatch):
    from tools.t06 import prepare_legacy_dataset as prep
    root,p=synthetic; report,_,_,overlap,samples,hashes=dataset.audit_dataset(root,p)
    raw,expected,sums=expected_files(common.REPO,p,report,overlap,samples,hashes)
    def fail(*args): raise RuntimeError('simulated write failure')
    monkeypatch.setattr(prep,'write_filtered',fail)
    out=tmp_path/'out'/'protocol'
    with pytest.raises(RuntimeError,match='simulated'): publish(out,root,p,raw,expected,sums)
    assert not out.exists() and not list(out.parent.glob('.t06-01-stage-*'))
