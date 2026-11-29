import csv, hashlib, json
from pathlib import Path
import numpy as np
from .metrics import require, validate, ALPHA, Q0

SEEDS=(42,123,2026)
ROLES=('clip_joint','siglip_joint','clip_alpha','siglip_alpha','clip_q0','siglip_q0')
SPLIT_HASH='b32725b5e4f3a8028cf1ac7082238d84356a304af0d9b044aec94a09ccf6df77'
SYSTEMS={'CLIP joint':('clip_joint','clip_joint'),'SigLIP joint':('siglip_joint','siglip_joint'),'CLIP α + CLIP Q0':('clip_alpha','clip_q0'),'CLIP α + SigLIP Q0':('clip_alpha','siglip_q0'),'SigLIP α + CLIP Q0':('siglip_alpha','clip_q0'),'SigLIP α + SigLIP Q0':('siglip_alpha','siglip_q0')}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def indexed(rows, keys):
    result={}
    for r in rows:
        key=tuple(str(r[k]) for k in keys)
        require(key not in result,f'Duplicate key {key}')
        result[key]=r
    return result

def verify_artifacts(root):
    audit=read_json(root/'final/validation_only/final_audit.json')
    require(audit['scope']=='validation_only' and audit['test_evaluated'] is False,'Invalid audit scope')
    require(len(audit['files'])==41,'Unexpected audit coverage')
    seen=set()
    for r in audit['files']:
        p=Path(r['path']).resolve(); require(p.is_relative_to(root.resolve()) and 'test' not in p.relative_to(root.resolve()).parts,'Unsafe historical path')
        require(p not in seen,'Duplicate artifact'); seen.add(p)
        require(p.stat().st_size==r['size_bytes'] and sha(p)==r['sha256'],f'Historical artifact mismatch: {p}')
    return len(seen)

def load_cache(path,seed,role,n=1400):
    meta=read_json(path.with_suffix('.json'))
    require(meta['prediction_npz_sha256']==sha(path),f'Cache checksum: {path}')
    require(meta['seed']==seed and meta['role']==role and meta['split']=='val' and meta['inference_precision']=='bf16' and meta['sample_count']==n,'Cache metadata mismatch')
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    expected_heads={'alpha_logits','q0_logits'} if role.endswith('_joint') else {role.split('_')[1]+'_logits'}
    require(set(d)=={'sample_ids','true_alpha','true_q0'}|expected_heads,'Unexpected cache keys')
    ids=d['sample_ids']; require(ids.shape==(n,) and ids.dtype.kind in 'US' and len(set(ids.tolist()))==n,'Invalid sample IDs')
    for task,c in [('alpha',7),('q0',5)]:
        y=d['true_'+task]; require(y.shape==(n,) and y.dtype.kind in 'iu' and np.all((y>=0)&(y<c)),'Invalid truth')
        if role.endswith(('joint',task)): validate(y,d[task+'_logits'],c)
        elif task+'_logits' in d: validate(y,d[task+'_logits'],c)
    return d,meta

def audit(root,split_csv,full=False):
    manifest=read_json(root/'evaluation/val/evaluation_manifest.json')
    require(manifest['split']=='val' and manifest['split_sha256']==SPLIT_HASH and sha(split_csv)==SPLIT_HASH,'Split mismatch')
    require(manifest['seeds']==list(SEEDS) and manifest['samples_per_seed']==1400,'Manifest coverage')
    require(manifest['systems']=={k:dict(alpha_source=a,q0_source=q) for k,(a,q) in SYSTEMS.items()},'System mapping mismatch')
    require(manifest['class_values']=={'alpha':ALPHA.tolist(),'q0':Q0.tolist()},'Class mapping mismatch')
    prov=indexed(manifest['provenance'],('seed','role')); candidates=indexed(read_csv(root/'audit/checkpoint_candidates.csv'),('seed','role'))
    expected={(str(s),r) for s in SEEDS for r in ROLES}; require(set(prov)==set(candidates)==expected,'Provenance coverage')
    paths=set((root/'predictions/val').glob('seed-*/*.npz')); require(paths=={root/'predictions/val'/f'seed-{s}'/(r+'.npz') for s in SEEDS for r in ROLES},'Unexpected cache coverage')
    caches={}; records=[]; ref=None
    for seed in SEEDS:
        for role in ROLES:
            key=(str(seed),role); row=candidates[key]; pr=prov[key]
            d,m=load_cache(root/'predictions/val'/f'seed-{seed}'/(role+'.npz'),seed,role)
            for field in ('run_id','moments','training_strategy','inference_precision','checkpoint_sha256','config_sha256','split_sha256'):
                require(m[field]==pr[field],f'Provenance mismatch {key} {field}')
            require(m['split_sha256']==SPLIT_HASH and m['prediction_npz_sha256']==pr['prediction_sha256'],'Hash metadata mismatch')
            cp=Path(row['checkpoint']); cfg=Path(m['config_path']); run=Path(row['run_directory'])
            require(cp.is_file() and cfg.is_file() and cp.resolve().is_relative_to(run.resolve()) and cfg.resolve().is_relative_to(run.resolve()),'Missing or inconsistent run files')
            if 'checkpoint' in m: require(cp.resolve()==Path(m['checkpoint']).resolve(),'Checkpoint path mismatch')
            if 'run_id' in row: require(row['run_id']==m['run_id'],'Run ID mismatch')
            require(m['run_id']==run.name and Path(m['split_csv']).resolve()==Path(split_csv).resolve(),'Run/split path mismatch')
            require(cp.name==f"best_epoch_{int(m['checkpoint_best_epoch']):06d}.pth",'Checkpoint epoch mismatch')
            cfg_data=read_json(cfg)
            require(cfg_data['model']==m['model'] and cfg_data['strategy']==m['training_strategy'] and cfg_data['moments']==m['moments'],'Configuration identity mismatch')
            if full: require(sha(cp)==m['checkpoint_sha256'] and sha(cfg)==m['config_sha256'],'Checkpoint/config checksum mismatch')
            triple=tuple(d[k] for k in ('sample_ids','true_alpha','true_q0'))
            if ref is None: ref=triple
            require(all(np.array_equal(x,y) for x,y in zip(ref,triple)),'Cache alignment mismatch')
            require(np.array_equal(np.bincount(d['true_alpha'].astype(int),minlength=7),[200]*7) and np.array_equal(np.bincount(d['true_q0'].astype(int),minlength=5),[280]*5) and np.array_equal(np.bincount(d['true_alpha'].astype(int)*5+d['true_q0'].astype(int),minlength=35),[40]*35),'Class balance mismatch')
            caches[seed,role]=d; records.append(dict(seed=seed,role=role,run_id=m['run_id'],checkpoint=str(cp),config_path=str(cfg),run_directory=str(run),checkpoint_sha256=m['checkpoint_sha256'],config_sha256=m['config_sha256'],prediction_sha256=m['prediction_npz_sha256'],split_sha256=SPLIT_HASH,moments=m['moments'],training_strategy=m['training_strategy'],checkpoint_best_epoch=m['checkpoint_best_epoch'],checkpoint_best_validation_metric=m['checkpoint_best_validation_metric']))
    # Check actual split membership and physical labels independently of cache ordering.
    split=read_csv(split_csv); expected_ids={r['agg_file_path']:(float(r['alpha']),float(r['q0'])) for r in split}
    require(len(split)==len(expected_ids)==1400,'Split ID coverage')
    for sid,a,q in zip(*ref):
        s=str(sid); require(s in expected_ids,f'Cache ID not in validation split: {s}')
        require(np.allclose(expected_ids[s],[ALPHA[a],Q0[q]],atol=1e-12,rtol=0),'Split label mismatch')
    return caches,records
