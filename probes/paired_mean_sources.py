"""Persist complete original-only context means for a prospective V26 successor."""
from pathlib import Path

import numpy as np

from cadence.observed_context_means import ObservedContextMeans, collect_observed_context_means
from probes.accepted_context_stream import PreparedAcceptedContext
from probes.audit_occupancy_graph import array_sha
from probes.paired_mean_audit import freeze_contract
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_regression import atomic_json


ARRAYS = ('source_times', 'translations', 'visible', 'background', 'image')


def collect_tables(prepared):
    """One additional complete original pass; no query/referee capability."""
    if (not isinstance(prepared, PreparedAcceptedContext)
            or any(hasattr(prepared.source, name) for name in ('truth', 'render', 'background_at'))):
        raise ValueError('prepared restricted original source required')
    verify_files(prepared.input_bindings)
    tables, visited = {}, []
    for art in ('a', 'b'):
        ids = tuple(i for i in range(49) if prepared.identities[i] == art)
        def originals():
            for sid in ids:
                value = prepared.source.source_observation(sid)
                visited.append(sid)
                yield value
        tables[art] = collect_observed_context_means(originals(), prepared.source.local_shape,
            drawing_id=art, expected_fingerprints={i: prepared.fit['source_hashes'][str(i)] for i in ids},
            outside_known=prepared.fit['outside_known'][art],
            outside_provenance='accepted source fit outside_known; authenticated by prepared.input_bindings')
    if sorted(visited) != list(range(49)):
        raise ValueError('each of all49 originals must be collected exactly once')
    freeze_contract(prepared, tables, {i: frozenset() for i in range(121)})
    verify_files(prepared.input_bindings)
    return tables


def save_tables(prepared, tables, directory):
    """Save complete original evidence, with every member and receipt hash-bound."""
    directory = Path(directory).resolve()
    if directory.exists():
        raise ValueError('fresh source mean directory required')
    _, _, mean_hashes = freeze_contract(prepared, tables, {i: frozenset() for i in range(121)})
    verify_files(prepared.input_bindings)
    directory.mkdir(parents=True)
    entries, bindings = {}, {}
    for art, table in sorted(tables.items()):
        path = directory/(art+'.npz')
        values = {name: getattr(table, name) for name in ARRAYS}
        np.savez_compressed(path, **values)
        digest = sha(path)
        bindings[str(path)] = digest
        entries[art] = dict(path=str(path), sha256=digest, drawing_id=art,
            source_ids=list(table.source_ids), source_fingerprints=list(table.source_fingerprints),
            screen_shape=list(table.screen_shape), local_shape=list(table.local_shape),
            outside_known=table.outside_known, outside_provenance=table.outside_provenance,
            array_hashes={name: array_sha(value) for name, value in values.items()},
            logical_bytes=sum(value.nbytes for value in values.values()))
    verify_files(bindings)
    verify_files(prepared.input_bindings)
    report = dict(status='complete_original_only_context_means',
        key=prepared.fit['scene_id']+'-'+prepared.fit['condition'],
        source_hashes=dict(prepared.fit['source_hashes']),
        source_roster={str(i): art for i, art in enumerate(prepared.identities)},
        additional_original_passes=1, originals_per_pass=49, query_target_access=False,
        evidence_bindings=dict(prepared.input_bindings), tables=entries,
        mean_array_hashes=mean_hashes, output_bindings=bindings)
    path = directory/'report.json'
    atomic_json(path, report, exclusive=True)
    return dict(path=str(path), sha256=sha(path), report=report)


def load_tables(prepared, item):
    """Restore only bound tables; source collection authentication is upstream."""
    path = Path(item['path']).resolve()
    verify_files({str(path): item['sha256']})
    report = read(path)
    if (report != item['report'] or report['status'] != 'complete_original_only_context_means'
            or report['key'] != prepared.fit['scene_id']+'-'+prepared.fit['condition']
            or report['source_hashes'] != dict(prepared.fit['source_hashes'])
            or report['source_roster'] != {str(i): art for i, art in enumerate(prepared.identities)}
            or report['additional_original_passes'] != 1 or report['originals_per_pass'] != 49
            or report['query_target_access'] is not False
            or report['evidence_bindings'] != dict(prepared.input_bindings)
            or set(report['tables']) != {'a', 'b'}):
        raise ValueError('complete original-only mean receipt differs')
    expected = {str(path.parent/(art+'.npz')): entry['sha256']
        for art, entry in report['tables'].items()}
    if report['output_bindings'] != expected:
        raise ValueError('complete source table output registry differs')
    bindings = {**report['evidence_bindings'], **expected, str(path): item['sha256']}
    verify_files(bindings)
    tables = {}
    for art, entry in sorted(report['tables'].items()):
        if entry['path'] != str(path.parent/(art+'.npz')) or entry['drawing_id'] != art:
            raise ValueError('bound artwork archive path differs')
        with np.load(entry['path'], allow_pickle=False) as archive:
            if len(archive.files) != len(ARRAYS) or set(archive.files) != set(ARRAYS):
                raise ValueError('exact five-member mean source archive required')
            values = {name: archive[name] for name in ARRAYS}
        if (entry['array_hashes'] != {name: array_sha(value) for name, value in values.items()}
                or entry['logical_bytes'] != sum(value.nbytes for value in values.values())):
            raise ValueError('source archive member hashes or logical bytes differ')
        table = ObservedContextMeans(art, tuple(entry['source_ids']), tuple(entry['source_fingerprints']),
            values['source_times'], values['translations'], tuple(entry['screen_shape']),
            values['visible'], values['background'], values['image'],
            entry['outside_known'], entry['outside_provenance'])
        if list(table.local_shape) != entry['local_shape']:
            raise ValueError('source archive local shape differs')
        tables[art] = table
    _, _, actual = freeze_contract(prepared, tables, {i: frozenset() for i in range(121)})
    if actual != report['mean_array_hashes']:
        raise ValueError('full restored mean arrays or censor flags differ')
    verify_files(bindings)
    return tables, bindings
