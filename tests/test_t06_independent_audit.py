import json
import numpy as np
import pytest
from tools.t06 import independent_audit as a
from tools.t06 import report_inference as report
from tools.t06.common import load, REPO, PROTOCOL_REL
from tools.t06.evaluate_cached import evaluate_conditions
from tools.t06.production_evaluation import artifacts
from tools.t06.production_archive import publish, csv_bytes


@pytest.fixture(scope='module')
def fixture():
    p=load(REPO/PROTOCOL_REL); rng=np.random.default_rng(2026)
    y=np.repeat(np.arange(7),5); q=np.tile(np.arange(5),7); ids=np.array([f'id-{i}' for i in range(35)])
    c=dict(sample_ids=ids,true_alpha=y,true_q0=q,alpha_logits=rng.integers(-5,6,(35,7)).astype('float32'),q0_logits=rng.integers(-5,6,(35,5)).astype('float32'))
    keep=np.isin(y,[0,2,4])&np.isin(q,[0,1,2,3]); overlap={i:10*(j%2) for j,i in enumerate(ids[keep])}
    caches={s:{**c,'alpha_logits':(c['alpha_logits']+rng.integers(-2,3,c['alpha_logits'].shape)).astype('float32')} for s in a.SEEDS}
    raw=artifacts({s:evaluate_conditions(caches[s],p,'cpu',overlap) for s in a.SEEDS},{'status':'synthetic'})
    return raw,a.expected_tables(caches,p,overlap)


def test_all_independent_reconstructions(fixture):
    raw,(tab,gs,conf,n)=fixture; checks,diffs=a.compare_all(raw,tab,gs,conf)
    assert n==393 and len(gs)==27 and len(checks)==10 and len(diffs)>2000
    assert max(r['max_absolute_difference'] for r in checks)<1e-12


@pytest.mark.parametrize('path,key,value',[
    ('predictions/per_sample.csv','joint_order','[1]'),('metrics/per_seed.csv','value','0.999999'),('metrics/per_class.csv','support','-1'),('factorial/effects.csv','seed_42','999'),('metrics/source_overlap.csv','n','0'),('paired_comparisons/transitions.csv','correct_to_incorrect','1'),('metrics/summary_mean_sd.csv','sample_sd','999'),('paired_comparisons/seed_differences.csv','mean','999')])
def test_tampered_tables(fixture,path,key,value):
    raw,(tab,gs,conf,n)=fixture; raw=dict(raw);rs=a.rows(raw[path]);rs[0][key]=value;raw[path]=csv_bytes(rs)
    with pytest.raises(ValueError):a.compare_all(raw,tab,gs,conf)


def test_duplicate_and_missing_rows(fixture):
    raw,(tab,gs,conf,n)=fixture;path='metrics/per_seed.csv';rs=a.rows(raw[path]);bad=dict(raw)
    for r in (rs+[rs[0]],rs[1:]):
        bad[path]=csv_bytes(r)
        with pytest.raises(ValueError):a.compare_all(bad,tab,gs,conf)


def test_confusion_tampering(fixture):
    raw,(tab,gs,conf,n)=fixture;bad=dict(raw);cm=json.loads(raw['confusion_matrices/confusion.json']);cm['42/G0']['full']['joint'][0][0]+=1;bad['confusion_matrices/confusion.json']=json.dumps(cm).encode()
    with pytest.raises(ValueError):a.compare_all(bad,tab,gs,conf)


def test_archive_pin_and_extra(tmp_path):
    out=tmp_path/'archive';publish(out,{'x':b'x'});raw,pin=a.read_archive(out,names={'x'});assert raw=={'x':b'x'}
    with pytest.raises(ValueError):a.read_archive(out,'0'*64)
    (out/'extra').touch()
    with pytest.raises(ValueError):a.read_archive(out,pin)


def test_reporting_gate(fixture):
    raw,_=fixture
    with pytest.raises(ValueError):report.render(raw,{'status':'FAIL'},'synthetic')


def test_report_outputs(fixture,tmp_path):
    raw,_=fixture;receipt={'status':'PASS','production_manifest_sha256':a.PIN}
    out=report.render(raw,receipt,'synthetic');assert len(out)==38
    assert sum(k.endswith('.pdf') for k in out)==12 and sum(k.endswith('.png') for k in out)==12
    assert all(v.startswith(b'%PDF') for k,v in out.items() if k.endswith('.pdf'))
    assert all(v.startswith(b'\x89PNG') for k,v in out.items() if k.endswith('.png'))
    assert report.render(raw,receipt,'synthetic')==out
    dest=tmp_path/'report';assert publish(dest,out)=='PUBLISHED';assert publish(dest,out)=='ALREADY_IDENTICAL'


def test_production_size_independent_reconstruction():
    p=load(REPO/PROTOCOL_REL); rng=np.random.default_rng(123)
    ya=np.repeat(np.repeat(np.arange(7),5),40); yq=np.repeat(np.tile(np.arange(5),7),40)
    ids=np.array([f'aggregate-{i:04d}' for i in range(1400)])
    keep=np.isin(ya,[0,2,4])&np.isin(yq,[0,1,2,3]); overlap={i:10*(j%2) for j,i in enumerate(ids[keep])}
    caches={s:dict(sample_ids=ids,true_alpha=ya,true_q0=yq,alpha_logits=rng.normal(size=(1400,7)).astype('float32'),q0_logits=rng.normal(size=(1400,5)).astype('float32')) for s in a.SEEDS}
    raw=artifacts({s:evaluate_conditions(caches[s],p,'cpu',overlap) for s in a.SEEDS},{'status':'synthetic'})
    tab,gs,conf,n=a.expected_tables(caches,p,overlap)
    checks,diffs=a.compare_all(raw,tab,gs,conf)
    assert n==15720 and len(gs)==27 and len(tab['predictions/per_sample.csv'])==15720
    assert len(checks)==10 and max(r['max_absolute_difference'] for r in checks)<1e-12
