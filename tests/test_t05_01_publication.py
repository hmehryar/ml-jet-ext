from pathlib import Path
import hashlib
import json
import pandas as pd
import pytest
from tools.t05_01 import refine_publication as r


def test_template():
    source = Path(r.__file__).with_name('publication_extension.tex').read_text()
    assert r'\onecolumn' not in source
    assert source.count(r'\begin{figure*}') == 12
    assert source.count(r'\end{figure*}') == 12


def test_table(tmp_path):
    (tmp_path / 'sec/t05_01').mkdir(parents=True)
    data = pd.DataFrame([dict(model='clip', metric_mean=.2, metric_sd=.01)])
    r.table(tmp_path, 'test', data, 'Caption', ['model'], [('metric', 'Accuracy', 100, 2)])
    text = (tmp_path / 'sec/t05_01/test.tex').read_text()
    assert r'\begin{table*}[!tp]' in text
    assert r'$20.00\pm1.00$' in text
    assert r'\end{table*}' in text


def test_manifest_rejects_unapproved(tmp_path):
    (tmp_path / 'reporting_manifest.json').write_text('{}')
    with pytest.raises(ValueError):
        r.verify(tmp_path)


def test_manifest_checks_artifacts(tmp_path, monkeypatch):
    artifact = tmp_path / 'data.csv'
    artifact.write_text('original')
    manifest = tmp_path / 'reporting_manifest.json'
    manifest.write_text(json.dumps({'status': 'PASS', 'artifacts': [
        {'path': 'data.csv', 'sha256': r.digest(artifact)} for _ in range(109)]}))
    monkeypatch.setattr(r, 'EXPECTED_MANIFEST_SHA256', r.digest(manifest))
    assert r.verify(tmp_path)['status'] == 'PASS'
    artifact.write_text('changed')
    with pytest.raises(AssertionError):
        r.verify(tmp_path)
