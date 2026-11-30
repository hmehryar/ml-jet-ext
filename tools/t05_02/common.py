"""CPU-only utilities and approved protocol guards."""
import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLAN = REPO / 'config/t05_02/continuation_plan.json'
BASE = '9e26b401ad6bf8843552506ddaef347b91f93b08'
BRANCH = 'feat/t05-02-extended-joint-training'
ROOT = Path('/rs/rs_grp_mljet/ml-jet-ext/training_output/T05/t05_02_extended_joint')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def dump(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def inside(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe relative path')
    candidate = root / rel
    require(candidate.resolve().is_relative_to(root), 'Path escapes root')
    require(not any(p.is_symlink() for p in [candidate, *candidate.parents] if p != root and p.is_relative_to(root)), 'Symlink within protected tree')
    return candidate


def tree(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'Missing/unsafe source directory')
    result = {}
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), 'Source symlink: ' + str(path))
        if path.is_file():
            result[str(path.relative_to(root))] = sha(path)
    return result


def plan():
    require(sha(PLAN) == PLAN_SHA, 'Approved plan changed')
    p = load(PLAN)
    require(p['seeds'] == [42, 123, 2026] and p['arms'] == ['exact', 'restart25'], 'Matrix changed')
    require(p['milestones'] == [120, 160, 200] and p['evaluation'] == ['val'], 'Budget/scope changed')
    require(p['restart_fraction'] == .25 and p['restart_rates'] == dict(backbone=2.5e-6, adapter=2.5e-5, heads=2.5e-5), 'Restart changed')
    return p


def git_guard():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(REPO), *args], text=True).strip()
    head = git('rev-parse', 'HEAD')
    require(git('branch', '--show-current') == BRANCH, 'Use dedicated feature branch')
    require(not git('status', '--porcelain'), 'Commit Stage 3A and clean working tree first')
    require(subprocess.run(['git','-C',str(REPO),'merge-base','--is-ancestor',BASE,head]).returncode == 0, 'Wrong base')
    changed = git('diff','--name-only',BASE,head).splitlines()
    allowed = {'config/t05_02/continuation_plan.json','docs/T05-02-EXTENDED-JOINT-TRAINING.md','tests/test_t05_02_stage3a.py'}
    require(all(x in allowed or x.startswith('tools/t05_02/') for x in changed), 'Unexpected changes from approved base')
    return head

PLAN_SHA = "69d952875320e7f19d62620fcc60605e0ab91c89bb0db96b3ab9ad0e9ffae49d"
