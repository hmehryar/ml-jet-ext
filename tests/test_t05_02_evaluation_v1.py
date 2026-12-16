import copy
import hashlib
import numpy as np
import pytest
from tools.t05_02.evaluation_v1 import matrix, validate_predictions, regression


def digest(s): return hashlib.sha256(s.encode()).hexdigest()


def fixture():
    f={'baseline':{'parents':{}},'production_runs':[]}
    for s,e in [(42,75),(123,52),(2026,71)]:
        best=f'/parent/{s}/best.pth'; h=digest(best)
        f['baseline']['parents'][str(s)]={'best':best,'terminal':f'/parent/{s}/terminal.pth','best_metric':.2,'pins':{'best_epoch':e,'best_sha256':h,'terminal_sha256':digest(f'/parent/{s}/terminal.pth')},'standardized_baseline':{'joint_accuracy':.2,'joint_macro_f1':.2}}
        for a in ('exact','restart25'):
            child=f'/child/{a}/{s}'; p={'kind':'parent','path':best,'sha256':h,'epoch':e,'metric':.2}
            ex=91 if s==42 and a=='exact' else 87
            def ref(epoch): return {'kind':'child','path':f'epoch_{epoch:06d}/checkpoint.pth','sha256':digest(child+str(epoch)),'epoch':epoch,'metric':.21 if a=='exact' and s==42 else .19}
            ms={'80':{'row':{'val_joint_accuracy':.18}}}; protected={80,120,160,200,ex}
            for b in (120,160,200):
                ee=142 if a=='exact' and s==2026 and b>=160 else ex; protected.add(ee)
                x=ref(ee); ms[str(b)]={'epoch':b,'checkpoint_sha256':digest(child+str(b)),'row':{'val_joint_accuracy':.18},'best':x if a=='exact' and s==42 else p,'extension_best':x}
            f['production_runs'].append({'arm':a,'seed':s,'child':child,'protected_epochs':sorted(protected),'milestones':ms})
    return f


def test_matrix():
    refs,unique=matrix(fixture()); assert len(refs)==60 and len(unique)==31
    assert sum(r['owner']=='parent' for r in unique)==6
    assert {r['epoch'] for r in refs if r['arm']=='exact' and r['seed']==2026 and r['kind']=='extension_best'}=={87,142}

@pytest.mark.parametrize('bad',['duplicate','missing','future','foreign','unretained','alias'])
def test_bad_matrix(bad):
    f=fixture();r=f['production_runs'][0]
    if bad=='duplicate': f['production_runs'].append(copy.deepcopy(r))
    elif bad=='missing': f['production_runs'].pop()
    elif bad=='future': r['milestones']['120']['extension_best']['epoch']=142
    elif bad=='foreign': r['milestones']['120']['extension_best']['path']='../../bad.pth'
    elif bad=='unretained': r['protected_epochs'].remove(91)
    else: r['milestones']['120']['checkpoint_sha256']=r['milestones']['160']['checkpoint_sha256']
    with pytest.raises(ValueError): matrix(f)


def data():
    y=np.repeat(np.arange(35),40);ya=y//5;yq=y%5;ids=np.array([f'id{i}' for i in range(1400)])
    return dict(sample_ids=ids,true_alpha=ya,true_q0=yq,alpha_logits=np.eye(7)[ya],q0_logits=np.eye(5)[yq]),ids,ya,yq


def test_metrics():
    d,ids,ya,yq=data();m,_,cms,*_=validate_predictions(d,ids,ya,yq);assert m['joint_accuracy']==m['joint_macro_f1']==1;assert cms['joint'].trace()==1400

@pytest.mark.parametrize('bad',['ids','labels','nan','shape','keys'])
def test_bad_predictions(bad):
    d,ids,ya,yq=data()
    if bad=='ids': d['sample_ids']=ids[::-1]
    elif bad=='labels': d['true_alpha']=ya[::-1]
    elif bad=='nan': d['alpha_logits'][0,0]=np.nan
    elif bad=='shape': d['q0_logits']=d['q0_logits'][:,:4]
    else: d['extra']=0
    with pytest.raises(ValueError):validate_predictions(d,ids,ya,yq)


def test_regression():
    r=matrix(fixture())[0][0];f=fixture();assert regression({'joint_accuracy':.2,'joint_macro_f1':.2},r,f)=={'joint_accuracy':0.,'joint_macro_f1':0.}
    with pytest.raises(ValueError):regression({'joint_accuracy':.21,'joint_macro_f1':.2},r,f)
    with pytest.raises(ValueError):regression({'joint_accuracy':.2,'joint_macro_f1':.21},r,f)


def test_data_digest(tmp_path):
    from tools.t05_02.evaluation_v1 import data_digest
    root=tmp_path; split=root/'val.csv';split.write_text('example\n')
    (root/'x.npy').write_bytes(b'x');(root/'y.npy').write_bytes(b'y')
    info=(root,split,['x.npy','y.npy'],None,None)
    expected=data_digest(info)
    assert data_digest(info)==expected
    assert data_digest((root,split,['y.npy','x.npy'],None,None))!=expected
    (root/'x.npy').write_bytes(b'changed'); assert data_digest(info)!=expected


@pytest.mark.parametrize('bad',[None,'hash','metric','scope','regression','manifest'])
def test_cache(tmp_path,bad):
    from tools.t05_02.evaluation_v1 import cache_read
    from tools.t05_02 import common as c
    d,ids,ya,yq=data();metrics,*_=validate_predictions(d,ids,ya,yq)
    key=digest('checkpoint');manifest=digest('manifest');ref={'checkpoint_sha256':key,'expected_accuracy':1.,'arm':'exact','kind':'terminal'}
    p=tmp_path/'predictions.npz';np.savez_compressed(p,**d)
    receipt={'status':'PASS','split':'val','checkpoint_sha256':key,'manifest_sha256':manifest,'predictions_sha256':c.sha(p),'metrics':metrics,'regression_differences':{},'training_performed':False,'test_evaluated':False}
    if bad=='hash': receipt['predictions_sha256']='0'*64
    elif bad=='metric': receipt['metrics']['joint_accuracy']=0.
    elif bad=='scope': receipt['test_evaluated']=True
    elif bad=='regression': receipt['regression_differences']={'x':1.}
    elif bad=='manifest': receipt['manifest_sha256']='0'*64
    c.dump(tmp_path/'receipt.json',receipt)
    if bad is None: assert cache_read(tmp_path,ref,{},manifest,ids,ya,yq)[0]['joint_accuracy']==1.
    else:
        with pytest.raises(ValueError):cache_read(tmp_path,ref,{},manifest,ids,ya,yq)


def test_code_guard(tmp_path,monkeypatch):
    import subprocess
    from tools.t05_02 import common as c
    from tools.t05_02 import evaluation_v1 as ev
    def git(*args):return subprocess.check_output(['git','-C',str(tmp_path),*args],text=True).strip()
    git('init','-b',c.BRANCH);git('config','user.email','fixture@example.invalid');git('config','user.name','Fixture')
    (tmp_path/'training.py').write_text('frozen\n');git('add','training.py');git('commit','-m','base')
    base=git('rev-parse','HEAD');monkeypatch.setattr(ev,'TRAIN',base);monkeypatch.setattr(c,'REPO',tmp_path)
    with pytest.raises(ValueError):ev.code_identity()
    for p in ev.FILES:
        file=tmp_path/p;file.parent.mkdir(parents=True,exist_ok=True);file.write_text(p+'\n')
    git('add','.');git('commit','-m','add evaluation');assert ev.code_identity()['commit']==git('rev-parse','HEAD')
    (tmp_path/'training.py').write_text('changed\n')
    with pytest.raises(ValueError):ev.code_identity()
    git('add','training.py');git('commit','-m','change training')
    with pytest.raises(ValueError):ev.code_identity()


@pytest.mark.parametrize('case',['valid','missing_smoke','orphan','cpu_shortage'])
def test_launch_preview(tmp_path,monkeypatch,case):
    from types import SimpleNamespace
    from tools import t05_02
    from tools.t05_02 import evaluation_v1 as ev
    cpus={2,4,6,8} if case!='cpu_shortage' else {2}
    monkeypatch.setattr(ev.os,'sched_getaffinity',lambda _:cpus)
    monkeypatch.setattr(t05_02,'stage3c',SimpleNamespace(allocation=lambda **_:dict(migs=['MIG-a','MIG-b','MIG-c','MIG-d'])),raising=False)
    monkeypatch.setattr(ev,'status',lambda *a,**k:dict(verified=[] if case=='missing_smoke' else [0],missing=list(range(1,31)),pending=['.pending-x'] if case=='orphan' else []))
    if case=='valid':
        result=ev.launch(tmp_path,{}, {},'x',4,False);assert result['status']=='PREVIEW_ONLY'
        assert sorted(i for a in result['assignments'] for i in a['indices'])==list(range(1,31))
        assert len({a['cpu'] for a in result['assignments']})==4
        assert not list(tmp_path.iterdir())
    else:
        with pytest.raises(ValueError):ev.launch(tmp_path,{}, {},'x',4,False)
