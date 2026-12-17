import csv
import io
from types import SimpleNamespace
import numpy as np
import pytest
from tools.t06 import production_evaluation as prod
from tools.t06 import production_archive as archive
from tools.t06.evaluate_cached import evaluate_conditions
from tools.t06.common import load, REPO, PROTOCOL_REL


def fixture():
    p=load(REPO/PROTOCOL_REL); rng=np.random.default_rng(42)
    c=dict(sample_ids=np.array([str(i) for i in range(35)]),true_alpha=np.repeat(np.arange(7),5),true_q0=np.tile(np.arange(5),7),alpha_logits=rng.integers(-5,6,(35,7)).astype('float32'),q0_logits=rng.integers(-5,6,(35,5)).astype('float32'))
    keep=np.isin(c['true_alpha'],[0,2,4])&np.isin(c['true_q0'],[0,1,2,3]); overlap={i:10*(j%2) for j,i in enumerate(c['sample_ids'][keep])}
    return c,p,overlap


def test_synthetic_full_archive(tmp_path):
    c,p,overlap=fixture(); out=evaluate_conditions(c,p,'cpu',overlap)
    assert prod.validate_conditions(out,c,p,production=False)==131
    by_seed={s:out for s in prod.SEEDS}; raw=prod.artifacts(by_seed,{'status':'synthetic'})
    assert len(raw)==11
    assert len(list(csv.DictReader(io.StringIO(raw['predictions/per_sample.csv'].decode()))))==393
    dest=tmp_path/'results'; assert archive.publish(dest,raw)=='PUBLISHED'
    assert archive.verify(dest,raw)==11
    assert archive.publish(dest,raw)=='ALREADY_IDENTICAL'
    assert archive.verify(dest,raw)==11


def test_parity_complete():
    a={'x':np.array([1,2]),'y':[0.1,{'z':True}]}
    assert prod.parity(a,a)==dict(float_values=1,exact_values=3,max_absolute_difference=0.)
    with pytest.raises(ValueError):prod.parity({'x':a['x']},a)
    with pytest.raises(ValueError):prod.parity({'x':np.array([1,3]),'y':a['y']},a)
    with pytest.raises(ValueError):prod.parity({'x':a['x'],'y':[0.2,{'z':True}]},a)
    with pytest.raises(ValueError):prod.parity(np.array([np.nan]),np.array([np.nan]))


def test_corruption_and_conflict(tmp_path):
    dest=tmp_path/'out'; raw={'x/a':b'1'}; archive.publish(dest,raw)
    with pytest.raises(ValueError):archive.publish(dest,{'x/a':b'2'})
    assert (dest/'x/a').read_bytes()==b'1'
    (dest/'x/a').write_bytes(b'3')
    with pytest.raises(ValueError):archive.verify(dest,raw)
    assert (dest/'x/a').read_bytes()==b'3'


def test_inventory_extra_file(tmp_path):
    dest=tmp_path/'out'; raw={'a':b'1'}; archive.publish(dest,raw)
    (dest/'extra').touch()
    with pytest.raises(ValueError):archive.verify(dest,raw)


def test_unsafe_paths(tmp_path):
    with pytest.raises(ValueError):archive.publish(tmp_path/'out',{'../escape':b'x'})
    target=tmp_path/'target';target.mkdir(); dest=tmp_path/'out';dest.symlink_to(target,target_is_directory=True)
    with pytest.raises(ValueError):archive.publish(dest,{'a':b'x'})


def test_publication_failure_cleanup(tmp_path,monkeypatch):
    def fail(*a):raise OSError('simulated rename failure')
    monkeypatch.setattr(archive.os,'rename',fail)
    with pytest.raises(OSError):archive.publish(tmp_path/'out',{'a':b'x'})
    assert not (tmp_path/'out').exists() and not list(tmp_path.glob('.t06-02-stage-*'))


def test_unauthorized_before_io(monkeypatch):
    def fail():raise AssertionError('Input opened before authorization')
    monkeypatch.setattr(prod,'load_inputs',fail)
    with pytest.raises(ValueError,match='authorization'):prod.run(SimpleNamespace(authorization='wrong'))


def test_production_counts_fail_synthetic():
    c,p,overlap=fixture();out=evaluate_conditions(c,p,'cpu',overlap)
    with pytest.raises(ValueError,match='sample counts'):prod.validate_conditions(out,c,p)


def test_ranking_tamper():
    c,p,overlap=fixture();out=evaluate_conditions(c,p,'cpu',overlap)
    out['G1b']['samples']['joint_order'][0,0]=-1
    with pytest.raises(ValueError,match='ranking'):prod.validate_conditions(out,c,p,production=False)


def test_gpu_guard_no_fallback(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(ValueError,match='MIG'):prod.gpu_guard()


@pytest.mark.skipif(not __import__('torch').cuda.is_available(),reason='CUDA unavailable')
def test_cuda_production_parity():
    c,p,overlap=fixture();cpu=evaluate_conditions(c,p,'cpu',overlap);gpu=evaluate_conditions(c,p,'cuda',overlap)
    assert prod.validate_conditions(gpu,c,p,production=False)==131
    assert prod.parity(gpu,cpu)['max_absolute_difference']<=prod.ATOL


def test_end_to_end_mocked_hpc(tmp_path,monkeypatch):
    # Exercise the complete orchestrator with balanced synthetic production-sized
    # data; only live provenance, CUDA dispatch and historical references are mocked.
    c,p,_=fixture(); ids=np.array([f'id-{i}' for i in range(1400)])
    c={k:np.repeat(v,40,axis=0) for k,v in c.items()};c['sample_ids']=ids
    keep=np.isin(c['true_alpha'],[0,2,4])&np.isin(c['true_q0'],[0,1,2,3])
    overlap={i:10*(j%2) for j,i in enumerate(ids[keep])}
    root=tmp_path; parent=root/'training_output/T06';parent.mkdir(parents=True)
    protocol_dir=root/p['output_rel'];protocol_dir.mkdir()
    cfg=protocol_dir/'source_overlap_by_config.csv';cfg.write_bytes(b'fixture\n')
    from tools.t06.common import sha
    source={'synthetic':'source'}
    inputs={'source_overlap_by_config.csv':sha(cfg)}
    monkeypatch.setattr(prod,'load_inputs',lambda:(p,root,{'status':'synthetic'},inputs,overlap,{s:c for s in prod.SEEDS},[],source,{'backend':'mock'}))
    monkeypatch.setattr(prod,'source_guard',lambda:source)
    monkeypatch.setattr(prod,'historical_check',lambda *a:{'status':'mock'})
    monkeypatch.setattr(prod,'evaluate_conditions',lambda c,p,device,overlap:evaluate_conditions(c,p,'cpu',overlap))
    args=SimpleNamespace(authorization=prod.TOKEN,preflight=True,apply=False)
    assert prod.run(args)['status']=='PREFLIGHT_PASS'
    assert not (root/prod.OUTPUT).exists()
    args.preflight=False;args.apply=True
    r=prod.run(args);assert r['status']=='PUBLISHED' and r['observations']==15720 and r['files_verified']==14
    assert prod.run(args)['status']=='ALREADY_IDENTICAL'
    args.apply=False;assert prod.run(args)['status']=='VERIFIED'
