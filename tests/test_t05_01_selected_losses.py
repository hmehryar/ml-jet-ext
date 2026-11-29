import csv,json
import pytest
from tools.t05_01.recover_selected_losses import recover

def make(tmp_path,duplicate=False,missing=False):
    cfg=tmp_path/'config.resolved.json';cfg.write_text(json.dumps({'loss':{'lambda':0.5}}))
    p=tmp_path/'moment_epoch_metrics.csv'
    with p.open('w') as f:
        w=csv.writer(f);w.writerow(['epoch','val_joint_accuracy','train_loss','val_loss','val_alpha_ordinal_loss','val_alpha_physical_mae_loss'])
        for e in range(1,81):
            if missing and e==75:continue
            w.writerow([e,1 if e==75 else .5,2,3,0,''])
        if duplicate:w.writerow([75,1,2,3,0,''])
    return dict(role='clip_joint',run_directory=str(tmp_path),checkpoint=str(tmp_path/'best_epoch_000075.pth'),config_path=str(cfg))

def test_selected(tmp_path):
    r=recover(make(tmp_path));assert r['selected_epoch']==75 and r['history_val_loss']==3
    assert r['history_val_alpha_ordinal_loss']==0 and r['history_val_alpha_physical_mae_loss'] is None

@pytest.mark.parametrize('kw',[{'duplicate':True},{'missing':True}])
def test_bad_history(tmp_path,kw):
    with pytest.raises(ValueError):recover(make(tmp_path,**kw))
