"""Metadata-only audit. No aggregate/source tensor reads and no split discovery."""
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from .common import require, relative, inside, split_file, sha, SPLITS, mapping

COLUMNS = ['agg_file_path', 'alpha', 'config', 'q0', 'source_file_paths']


def grid(p, key):
    return [tuple(Decimal(str(v)) for v in p[key][h]) for h in ('alpha', 'q0')]


def rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == COLUMNS, 'Manifest schema mismatch')
        for r in reader:
            require(None not in r and all(v is not None for v in r.values()), 'Malformed row')
            yield r


def row_pair(r):
    return Decimal(r['alpha']), Decimal(r['q0'])


class HashWriter:
    def __init__(self):
        self.h = hashlib.sha256()
    def write(self, text):
        self.h.update(text.encode('utf-8'))
        return len(text)
    def hexdigest(self):
        return self.h.hexdigest()


def writer(stream, columns=COLUMNS):
    return csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')


def audit_dataset(root, p):
    full = grid(p, 'full'); legacy = grid(p, 'legacy')
    full_pairs = set(product(*full)); legacy_pairs = set(product(*legacy))
    config_pair, pair_config = {}, {}
    labels, legacy_ids, groups, summary, filtered_sha = {}, {}, {}, {}, {}
    # Retain source metadata only for legacy rows, not tensors. Process one class
    # at a time for set construction; source strings are released after each class.
    source_rows = {s: defaultdict(list) for s in SPLITS}
    for split in SPLITS:
        path = split_file(root, split, p['split_hashes'][split])
        counts, retained, seen_groups = Counter(), Counter(), set()
        identities, selected = {}, set()
        sink = HashWriter(); w = writer(sink); w.writeheader()
        for r in rows(path):
            pair = row_pair(r); agg = r['agg_file_path']; cfg = r['config']
            require(pair in full_pairs, 'Unknown physical class')
            require(relative(agg).parent.as_posix() == cfg, 'Aggregate/config mismatch')
            require(agg not in identities, 'Duplicate aggregate identity')
            require(config_pair.setdefault(cfg, pair) == pair and
                    pair_config.setdefault(pair, cfg) == cfg, 'Non-bijective configuration mapping')
            src = r['source_file_paths'].split('|')
            require(len(src) == p['source_count'] and len(set(src)) == len(src),
                    'Invalid source count or repeated source within aggregate')
            for item in src:
                relative(item)
            fingerprint = hashlib.sha256(json.dumps(sorted(src), separators=(',', ':')).encode()).hexdigest()
            require(fingerprint not in seen_groups, 'Duplicate complete source group')
            seen_groups.add(fingerprint)
            identities[agg] = (full[0].index(pair[0]), full[1].index(pair[1]))
            counts[pair] += 1
            if pair in legacy_pairs:
                selected.add(agg); retained[pair] += 1; w.writerow(r)
                file = inside(root, agg)
                require(file.is_file() and file.stat().st_size == p['aggregate_bytes'],
                        f'Aggregate unavailable or unexpected size: {agg}')
                source_rows[split][pair].append((agg, r['source_file_paths']))
        support = p['split_support'][split]
        require(counts == Counter({v: support for v in full_pairs}), 'Full grid balance mismatch')
        require(retained == Counter({v: support for v in legacy_pairs}), 'Legacy grid balance mismatch')
        require(sha(path) == p['split_hashes'][split], 'Manifest changed during audit')
        labels[split], legacy_ids[split], groups[split] = identities, selected, seen_groups
        filtered_sha[split] = sink.hexdigest()
        summary[split] = {'full': len(identities), 'legacy': len(selected), 'per_configuration': support,
                          'aggregate_bytes': p['aggregate_bytes'], 'filtered_sha256': sink.hexdigest()}
    require(not set(labels['train']) & set(labels['val']), 'Cross-split aggregate overlap')
    require(not groups['train'] & groups['val'], 'Cross-split complete source group overlap')
    overlap_rows, sample_rows = [], []
    totals = Counter()
    for a, q in product(*legacy):
        pair = (a, q)
        tr = set(); va = set(); affected = shared_occ = occurrences = 0
        for _, raw in source_rows['train'].pop(pair):
            tr.update(raw.split('|'))
        for agg, raw in source_rows['val'].pop(pair):
            src = raw.split('|'); va.update(src)
            n = sum(x in tr for x in src)
            affected += int(n > 0); shared_occ += n; occurrences += len(src)
            sample_rows.append({'agg_file_path': agg, 'alpha': str(a), 'q0': str(q),
                                'shared_source_occurrences': n, 'source_occurrences': len(src)})
        row = dict(train_unique=len(tr), val_unique=len(va), shared_unique=len(tr & va),
                   val_affected_aggregates=affected, val_shared_source_occurrences=shared_occ,
                   val_total_source_occurrences=occurrences)
        totals.update(row)
        overlap_rows.append(dict(alpha=str(a), q0=str(q), **row))
    require(dict(totals) == p['expected_overlap'], 'Historical overlap diagnostic changed')
    result = {'status': 'PASS', 'splits': summary, 'overlap': dict(totals),
              'overlap_scope': 'within_configuration_summed_not_global',
              'aggregate_id_overlap': 0, 'complete_source_group_overlap': 0,
              'tensor_contents_checked': False}
    return result, labels, legacy_ids, overlap_rows, sample_rows, filtered_sha


def write_filtered(root, p, split, stream):
    path = split_file(root, split, p['split_hashes'][split])
    allowed = set(product(*grid(p, 'legacy')))
    w = writer(stream); w.writeheader()
    for r in rows(path):
        if row_pair(r) in allowed:
            w.writerow(r)
    require(sha(path) == p['split_hashes'][split], 'Manifest changed during preparation')


def csv_bytes(records):
    require(bool(records), 'Empty diagnostic')
    out = io.StringIO(newline=''); w = writer(out, list(records[0])); w.writeheader(); w.writerows(records)
    return out.getvalue().encode('utf-8')
