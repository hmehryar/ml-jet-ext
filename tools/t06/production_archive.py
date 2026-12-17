"""Deterministic, checksum-verified Stage 2E publication on one filesystem."""
import csv
import fcntl
import io
import os
import shutil
import tempfile
from pathlib import Path
from .common import digest, require, relative, sha, inside
from .prepare_legacy_dataset import sync_dir


def csv_bytes(rows):
    require(bool(rows), 'Empty table')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def inventory(raw):
    require(bool(raw) and 'SHA256SUMS' not in raw, 'Invalid output inventory')
    for rel, content in raw.items():
        relative(rel)
        require(isinstance(content, bytes), 'Expected artifact bytes')
    return ''.join(f'{digest(raw[k])}  {k}\n' for k in sorted(raw)).encode('ascii')


def verify(out, raw):
    out = Path(out)
    require(out.is_dir() and not out.is_symlink(), 'Missing or unsafe output')
    sums = inventory(raw)
    dirs = {str(p) for k in raw for p in Path(k).parents if str(p) != '.'}
    found, found_dirs = set(), set()
    for path in out.rglob('*'):
        require(not path.is_symlink(), 'Archive symlink refused')
        rel = path.relative_to(out).as_posix()
        if path.is_dir(): found_dirs.add(rel)
        else:
            require(path.is_file(), 'Unexpected filesystem object')
            found.add(rel)
    require(found == set(raw) | {'SHA256SUMS'} and found_dirs == dirs, 'Archive inventory mismatch')
    require((out/'SHA256SUMS').read_bytes() == sums, 'Archive checksum manifest mismatch')
    for rel, content in raw.items():
        require(sha(inside(out, rel)) == digest(content), 'Archive content mismatch: '+rel)
    return len(raw)


def publish(out, raw):
    out = Path(out); parent = out.parent
    require(parent.is_dir() and not parent.is_symlink() and not out.is_symlink(), 'Unsafe publication parent')
    sums = inventory(raw)
    fd = os.open(parent/'.t06_02_legacy_inference.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            verify(out, raw)
            return 'ALREADY_IDENTICAL'
        stage = Path(tempfile.mkdtemp(prefix='.t06-02-stage-', dir=parent))
        try:
            for rel, contents in dict(raw, SHA256SUMS=sums).items():
                target = stage/rel; target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as f:
                    f.write(contents); f.flush(); os.fsync(f.fileno())
            verify(stage, raw)
            for directory in sorted((p for p in stage.rglob('*') if p.is_dir()), key=lambda p: -len(p.parts)):
                sync_dir(directory)
            sync_dir(stage)
            require(not out.exists() and not out.is_symlink(), 'Destination appeared during staging')
            os.rename(stage, out); sync_dir(parent)
            return 'PUBLISHED'
        finally:
            if stage.exists(): shutil.rmtree(stage)
