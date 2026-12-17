import numpy as np
import pytest
from tools.t06.common import load,REPO,PROTOCOL_REL
from tools.t06.evaluate_cached import evaluate_conditions,summarize


def fixture():
    p=load(REPO/PROTOCOL_REL);rng=np.random.default_rng(42)
    c=dict(sample_ids=np.array([str(i) for i in range(35)]),true_alpha=np.repeat(np.arange(7),5),true_q0=np.tile(np.arange(5),7),alpha_logits=rng.integers(-5,6,(35,7)).astype('float32'),q0_logits=rng.integers(-5,6,(35,5)).astype('float32'))
    return c,p


def test_all_conditions():
    c,p=fixture();o=evaluate_conditions(c,p)
    assert len(o)==9 and len(o['G0']['samples']['sample_ids'])==35
    assert sorted(len(v['candidate_joint']) for k,v in o.items() if k!='G0')==[12,15,16,20,20,25,28,35]
    for k,v in o.items():
        if k!='G0':
            assert len(v['samples']['sample_ids'])==12
            assert v['transitions_vs_G1a']['joint']['correct_to_incorrect']==0
            assert v['metrics']['joint_accuracy']>=o['G1a']['metrics']['joint_accuracy']
    assert o['G1b']['metrics']['alpha_within2']==1.
    assert o['G1b']['metrics']['joint_out_of_truth_space']==0.
    s=summarize({i:o for i in (42,123,2026)})
    assert s['summary']['G1b']['joint_accuracy']['sample_sd']==0
    assert s['paired']['G1b-G1a']['joint_accuracy']['mean']>=0
    assert len(s['factorial_effects'])==14
    assert 'three_way_interaction' in s['factorial_effects']
    for h,view in o['G1a']['confusion_views'].items():
        assert np.asarray(view['rectangular']).sum()==12
        assert np.asarray(view['collapsed']).sum()==12
        assert view['collapsed_columns'][-1]=='outside_truth_space'


def test_duplicate_identity_rejected():
    c,p=fixture(); c['sample_ids'][1]=c['sample_ids'][0]
    with pytest.raises(ValueError):evaluate_conditions(c,p)


def test_no_live_restricted_cli():
    import subprocess,sys
    result=subprocess.run([sys.executable,'-m','tools.t06.evaluate_cached','--apply'],capture_output=True,text=True)
    # module has no live execution path; no results are written.
    assert result.returncode!=0 and 'not authorized' in result.stderr and not result.stdout


def test_overlap_alignment():
    c,p=fixture(); ids=c['sample_ids'][np.isin(c['true_alpha'],[0,2,4])&np.isin(c['true_q0'],[0,1,2,3])]
    overlap={i:(10 if j%2 else 0) for j,i in enumerate(ids)}
    out=evaluate_conditions(c,p,overlap_by_id=overlap)
    d=out['G1b']['source_overlap_diagnostics'];assert d['affected']['n']==6 and d['no_detected_overlap']['n']==6
    assert len(d['by_configuration'])==12
    overlap.pop(ids[0])
    with pytest.raises(ValueError,match='identity mismatch'):evaluate_conditions(c,p,overlap_by_id=overlap)


@pytest.mark.skipif(not __import__('torch').cuda.is_available(),reason='CUDA unavailable')
def test_cuda_condition_parity():
    from tools.t06.reproduce_historical import compare
    c,p=fixture();cpu=evaluate_conditions(c,p,'cpu');gpu=evaluate_conditions(c,p,'cuda')
    for name in cpu:
        a,b=cpu[name],gpu[name]
        compare(a['metrics'],b['metrics'],atol=1e-9)
        assert a['confusion']==b['confusion'] and a['per_class']==b['per_class']
        for key in ('pred_alpha','pred_q0','joint_order','joint_correct'):
            assert np.array_equal(a['samples'][key],b['samples'][key])
