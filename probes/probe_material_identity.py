"""Audit cached registration identities without changing old producers or motion."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadence.material_identity_graph import (IDENTITY_CONTRACT, audit_identity_cycles,
    build_material_identity_graph, registration_digest)


AUDITED_EXTRACTOR_SHA256 = '3b8bafbbbdf8b3ec5b6905576dca91e79058c1dceb23f87f32f7a7a229078706'


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, separators=(',', ':'), allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--prior-audit', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must be a new directory')
    root = Path(__file__).resolve().parents[1]
    registration = json.loads(args.registration.read_text())
    manifest_path = args.registration.parent / 'report.json'
    manifest = json.loads(manifest_path.read_text())
    extractor = root / 'cadence/registration_graph.py'
    extractor_hash = _hash(extractor)
    if (extractor_hash != AUDITED_EXTRACTOR_SHA256
            or manifest['code_sha256']['cadence/registration_graph.py'] != extractor_hash):
        raise ValueError('this coordinate-import contract requires the previously audited cached extractor bytes')
    registration_hash, manifest_hash = _hash(args.registration), _hash(manifest_path)
    old = None
    if args.prior_audit is not None:
        old = json.loads(args.prior_audit.read_text())
        if (old['registration_sha256'] != registration_hash or
                old['parent_report_sha256'] != manifest_hash):
            raise ValueError('prior audit does not bind these exact original evidence artifacts')
    sources = []
    for index, row in enumerate(manifest['sources']):
        digest = _hash(row['path'])
        if digest != row['sha256']:
            raise ValueError(f'original source hash changed: {row["path"]}')
        sources.append(dict(path=row['path'], sha256=digest))
        if (index + 1) % 25 == 0:
            print(f'Verified {index + 1}/{len(manifest["sources"])} original source files', flush=True)
    provenance = dict(identity_contract=IDENTITY_CONTRACT,
        registration_canonical_sha256=registration_digest(registration),
        registration_file_sha256=registration_hash, extractor_sha256=extractor_hash,
        source_manifest_sha256=manifest_hash,
        audit_note='Verified archived parent report, every original source hash and the inspected extractor bytes; '
                   '_features caches each observation once and removes duplicate coordinate locations before pair matching. '
                   'Exact serialized coordinates recover matched cache identities without rounding or proximity search.',
        original_cache_indices_exported=False,
        source_count=len(sources), prior_audit_sha256=None if args.prior_audit is None else _hash(args.prior_audit))
    graph = build_material_identity_graph(registration, provenance=provenance)
    print(json.dumps(graph.summary()), flush=True)
    cycles = audit_identity_cycles(graph)
    alternatives = []
    comparisons = []
    if old is not None:
        previous = {row['edge_index']: row for row in old['cycles']}
        for row in cycles:
            old_row = previous[row['edge_index']]
            current_counts = [j['shared_features'] for j in row['joins']]
            old_counts = [j['shared_features'] for j in old_row['joins']]
            comparisons.append(dict(edge_index=row['edge_index'],
                                    exact_counts_equal_prior_rounded_audit=current_counts == old_counts))
        for row in old['continuity_alternatives']:
            selections = {int(k): v for k, v in row['selections'].items()}
            current = audit_identity_cycles(graph, selections_by_edge=selections,
                                           cycle_edge_indices=[row['edge_index']])[0]
            current['selection_provenance'] = 'frozen prior audit counterfactual; not selected by this graph'
            current['selected_hypotheses'] = row['selections']
            current['prior_counterfactual_geometry_p90'] = row['p90_error']
            alternatives.append(current)
    failed = [r for r in cycles if r['original_geometry_status'] == 'inconsistent_cycle']
    passing = [r for r in cycles if r['original_geometry_status'] != 'inconsistent_cycle']
    summary = dict(graph.summary(), original_geometric_cycles=len(cycles),
        failed_geometric_cycles=len(failed),
        failed_geometric_cycles_with_zero_identity_joins=sum(r['zero_identity_joins'] > 0 for r in failed),
        passing_geometric_cycles_with_zero_identity_joins=sum(r['zero_identity_joins'] > 0 for r in passing),
        passing_zero_join_edges=[r['edge_index'] for r in passing if r['zero_identity_joins'] > 0],
        original_cycles_with_carried_witnesses=sum(r['carried_cycle_witnesses'] > 0 for r in cycles),
        original_cycles_with_conflicting_witnesses=sum(bool(r['witness_conflicts']) for r in cycles),
        frozen_counterfactual_cycles=len(alternatives),
        frozen_counterfactual_cycles_with_zero_identity_joins=sum(r['zero_identity_joins'] > 0 for r in alternatives),
        frozen_counterfactual_cycles_with_carried_witnesses=sum(r['carried_cycle_witnesses'] > 0 for r in alternatives),
        original_join_counts_reproduced=all(r['exact_counts_equal_prior_rounded_audit'] for r in comparisons)
            if comparisons else None)
    args.out.mkdir(parents=True)
    producers = {}
    for relative in ('cadence/material_identity_graph.py', 'eval/test_material_identity_graph.py',
                     'probes/probe_material_identity.py', 'cadence/registration_graph.py'):
        source = root / relative
        target = args.out / 'producers' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(source.read_bytes())
        producers[relative] = _hash(target)
    _write(args.out / 'identity-graph.json', graph.to_dict())
    _write(args.out / 'cycle-audit.json', dict(cycles=cycles, frozen_counterfactuals=alternatives,
                                              prior_count_comparisons=comparisons))
    _write(args.out / 'report.json', dict(summary=summary, provenance=provenance, sources=sources,
        producers=producers, registration_path=str(args.registration.resolve()),
        identity_graph_sha256=_hash(args.out / 'identity-graph.json'),
        cycle_audit_sha256=_hash(args.out / 'cycle-audit.json'),
        scope='new read-only source-evidence derivative; no old output, registration estimate or rendering modified'))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
