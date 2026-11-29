import pytest
from tools.t05_01.recover_historical_metrics import number, summarize, cohort

@pytest.mark.parametrize('value',[None,''])
def test_missing(value): assert number(value) is None

def test_zero(): assert number('0')==0

def test_nonfinite():
    with pytest.raises(ValueError): number('nan')

def test_group():
    common=dict(study='x',cohort='x',model='clip',task='joint',strategy='S4',moments='[1]',loss_spec='{}')
    result=summarize([dict(common,seed=s,val_loss=v) for s,v in zip((42,123,2026),(1,2,3))])[0]
    assert result['val_loss_mean']==2 and result['val_loss_sd']==1 and result['complete_three_seed_group']
    assert summarize([dict(common,seed=42,val_loss=1)]*2)[0]['status']=='duplicate_seed_no_aggregation'

def test_cohort(): assert cohort('t04_07_loss_pilot','foo-prod-v1')=='pilot_directory_production'
