"""T06-01 immutable protocol and filesystem utilities (Python 3.9+)."""
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
PROTOCOL_REL = 'config/t06/protocol_v1.json'
PROTOCOL_SHA256 = 'c3e04264c3fb6af222c457b1bcd937c9c95452f2b80290fbb77bf64a4acb4207'
SPLITS = ('train', 'val')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def load(path):
    return json.loads(Path(path).read_bytes())


def relative(value):
    p = PurePosixPath(value)
    require(bool(value) and not p.is_absolute() and '..' not in p.parts
            and str(p) == value and value != '.' and '\\' not in value
            and not any(ord(c) < 32 for c in value), 'Unsafe relative path')
    return p


def inside(root, rel):
    """Allow the Rs mount alias itself, but no symlinks beneath the resolved root."""
    root = Path(root).resolve(strict=True)
    p = root
    for part in relative(str(rel)).parts:
        p = p / part
        require(not p.is_symlink(), f'Symlink refused: {p}')
    require(p.resolve().is_relative_to(root), 'Path escapes root')
    return p


def checked_file(root, rel, expected=None):
    p = inside(root, rel)
    require(p.is_file(), f'Missing file: {p}')
    if expected is not None:
        require(sha(p) == expected, f'SHA256 mismatch: {p}')
    return p


def split_file(root, split, expected=None):
    require(split in SPLITS, 'Unauthorized split')
    return checked_file(root, f'splits/{split}.csv', expected)


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), '--no-pager', *args])


def protocol(repo=REPO):
    path = checked_file(repo, PROTOCOL_REL, PROTOCOL_SHA256)
    p = load(path)
    require(p['version'] == 'T06-PROTOCOL-v1.0', 'Wrong protocol version')
    require(p['authorization'] == dict(stage='T06-01', protocol_approved=True,
            prepare_manifests=True, restricted_inference=False,
            production_training=False, held_out_access=False), 'Authorization mismatch')
    require(set(p['split_hashes']) == set(SPLITS), 'Split scope mismatch')
    git(repo, 'merge-base', '--is-ancestor', p['base_commit'], 'HEAD')
    # Historical implementations must remain unchanged; additions under T06 are allowed.
    for paths in (('models', 'data', 'train_utils', 'config.py', 'train_t04.ipynb'),
                  ('tools/t05_01', 'tools/t05_02', 'config/t05_02')):
        require(not git(repo, 'diff', '--name-only', p['base_commit'], '--', *paths),
                'Frozen historical source changed')
        require(not git(repo, 'ls-files', '--others', '--exclude-standard', '--', *paths),
                'Untracked historical source present')
    return p


def mapping(p):
    f, l = p['full'], p['legacy']
    a = [f['alpha'].index(v) for v in l['alpha']]
    q = [f['q0'].index(v) for v in l['q0']]
    return {'full': f, 'legacy': l, 'alpha_legacy_to_full': a,
            'q0_legacy_to_full': q,
            'alpha_full_to_legacy': {str(v): i for i, v in enumerate(a)},
            'q0_full_to_legacy': {str(v): i for i, v in enumerate(q)},
            'joint_legacy_to_full': [i * len(f['q0']) + j for i in a for j in q],
            'joint_index_rule': 'alpha_index * q0_class_count + q0_index'}
