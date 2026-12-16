"""Prepare deterministic legacy train/val manifests after a full provenance audit."""
import argparse
import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path
from .common import (REPO, PROTOCOL_REL, PROTOCOL_SHA256, require, inside,
                     sha, digest, mapping, json_bytes, SPLITS)
from .dataset import write_filtered, csv_bytes
from .audit_provenance import audit_all

FILES = ('audit.json','class_mapping.json','protocol_v1.json','source_overlap_by_config.csv',
         'source_overlap_by_sample.csv','splits/train.csv','splits/val.csv')


def expected_files(repo, p, report, overlap, samples, hashes):
    raw = {'audit.json':json_bytes(report),'class_mapping.json':json_bytes(mapping(p)),
           'protocol_v1.json':(Path(repo)/PROTOCOL_REL).read_bytes(),
           'source_overlap_by_config.csv':csv_bytes(overlap),'source_overlap_by_sample.csv':csv_bytes(samples)}
    require(digest(raw['protocol_v1.json']) == PROTOCOL_SHA256, 'Protocol changed during audit')
    expected = {k:digest(v) for k,v in raw.items()}
    expected.update({f'splits/{s}.csv':hashes[s] for s in SPLITS})
    require(set(expected)==set(FILES), 'Unexpected output inventory')
    sums = ''.join(f'{expected[k]}  {k}\n' for k in sorted(expected)).encode('ascii')
    return raw, expected, sums


def verify_output(out, expected, sums):
    require(out.is_dir() and not out.is_symlink(), 'Output directory missing or unsafe')
    inventory=set()
    for path in out.rglob('*'):
        require(not path.is_symlink(), 'Output symlink refused')
        if path.is_dir():
            require(path.relative_to(out).as_posix()=='splits', 'Unexpected output directory')
        else:
            require(path.is_file(), 'Unexpected output object')
            inventory.add(path.relative_to(out).as_posix())
    require(inventory == set(expected) | {'SHA256SUMS'}, 'Unexpected output files')
    require((out/'SHA256SUMS').read_bytes()==sums, 'Output checksum manifest mismatch')
    for rel,h in expected.items():
        require(sha(inside(out,rel))==h, f'Output checksum mismatch: {rel}')


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def publish(out, data, p, raw, expected, sums):
    parent=out.parent
    require(not parent.is_symlink() and not out.is_symlink(), 'Unsafe destination')
    parent.mkdir(parents=True,exist_ok=True)
    lock=parent/'.t06_01_protocol.lock'
    fd=os.open(lock,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'a+b') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if out.exists():
            verify_output(out,expected,sums)
            return 'ALREADY_IDENTICAL'
        stage=Path(tempfile.mkdtemp(prefix='.t06-01-stage-',dir=parent))
        try:
            (stage/'splits').mkdir()
            for name, contents in raw.items():
                with (stage/name).open('xb') as f:
                    f.write(contents); f.flush(); os.fsync(f.fileno())
            for split in SPLITS:
                with (stage/'splits'/f'{split}.csv').open('x',newline='',encoding='utf-8') as f:
                    write_filtered(data,p,split,f); f.flush(); os.fsync(f.fileno())
            with (stage/'SHA256SUMS').open('xb') as f:
                f.write(sums); f.flush(); os.fsync(f.fileno())
            verify_output(stage,expected,sums)
            sync_dir(stage/'splits'); sync_dir(stage)
            require(not out.exists() and not out.is_symlink(), 'Destination appeared during preparation')
            os.rename(stage,out); sync_dir(parent)
            return 'PUBLISHED'
        finally:
            if stage.exists(): shutil.rmtree(stage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true',help='Publish only under the approved T06 Rs directory')
    args=parser.parse_args()
    p,root,data,report,overlap,samples,hashes=audit_all()
    out=inside(root,p['output_rel'])
    raw,expected,sums=expected_files(REPO,p,report,overlap,samples,hashes)
    if args.apply:
        status=publish(out,data,p,raw,expected,sums)
    else:
        if out.exists(): verify_output(out,expected,sums)
        status='DRY_RUN_PASS'
    print(json.dumps({'status':status,'output':str(out),'expected_sha256':expected},indent=2,sort_keys=True))

if __name__=='__main__': main()
