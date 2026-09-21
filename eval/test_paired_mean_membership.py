"""Tiny complete-clock source/context joins, with no actual corpus or target."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation, _readonly
from cadence.observed_context_means import collect_observed_context_means, ObservedContextMeans
from probes.accepted_context_stream import PreparedAcceptedContext
from probes import moving_context_validation as legacy
from probes import paired_mean_membership as subject


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return subject.sha(path)


def fixture(root, *, clean=False, outside=True, censored=False):
    screen, local = (4, 7), (2, 3)
    background = np.full((*screen, 3), [30, 60, 90], np.float32)
    background[:, 4:] = [90, 120, 150]
    background[1, 0, 0] = np.float32(0)
    visible = np.ones(screen, bool); visible[0, 6] = False
    observations, matrices, identities = {}, [], []
    for sid in range(49):
        art = 'a' if sid % 2 == 0 else 'b'
        matrix = np.eye(3); matrix[:2, 2] = [(sid % 4)*3-2, 1]
        image = background.copy()
        pair = legacy.extent(matrix[:2, 2], local, screen)
        if pair is not None:
            image[pair[1]] = [60 if art == 'a' else 100, 80, 110]
        if not clean: image += np.float32(((sid % 3)-1)*.25)
        image = np.clip(image, 0, 255).astype(np.float32)
        if censored and sid == 0: image[1, 0, 0] = 255
        observations[sid] = CompositeObservation(sid, art, sid/24, image, background, matrix, visible)
        matrices.append(matrix); identities.append(art)
    hashes = {str(sid): observation_fingerprint(obs) for sid, obs in observations.items()}
    facade = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'),
        screen_shape=screen, local_shape=local, source_observation=observations.__getitem__,
        drawing_id_at_source=lambda sid: identities[sid])
    canonical = {art: _readonly(np.array([[True, False, False], [False, False, True]])) for art in ('a', 'b')}
    fit = dict(scene_id='entry', condition='clean' if clean else 'grain', source_hashes=hashes,
        screen_shape=list(screen), local_shape=list(local), outside_known=dict(a=outside, b=outside),
        fixture_kwargs=dict(scene_id='entry', screen_shape=list(screen), noise_sigma=0 if clean else 1))
    bindings = {str(root/'source.json'): write(root/'source.json', fit)}
    prepared = PreparedAcceptedContext(facade, fit,
        {'current': {art: {'supported': value} for art, value in canonical.items()}},
        None, None, None, None, _readonly(np.stack(matrices)), tuple(identities), clean,
        'synthetic fixed contract', {}, bindings)
    tables = {art: collect_observed_context_means(
        [observations[sid] for sid in range(49) if identities[sid] == art], local,
        drawing_id=art, expected_fingerprints={sid: hashes[str(sid)] for sid in range(49) if identities[sid] == art},
        outside_known=outside, outside_provenance='synthetic fixed exterior' if outside else None)
        for art in ('a', 'b')}
    records, translations, roster, _, _ = legacy.source_tables(facade, hashes, fit['outside_known'])
    groups, frames, native_frames, totals, admitted, queries = [], [], [], Counter(), {}, []
    native_path = root/'v26/report.json'
    for index in range(121):
        sid, art, position = legacy.geometry(index, matrices, identities)
        source = observations[sid]
        qbits, qcensored = legacy.context_bits(records[art], background, position, visible, local)
        hbits, hcensored = legacy.context_bits(records[art], source.background, translations[sid], visible, local)
        qknown, qinside, _ = legacy.support_mask(canonical[art], position, screen, ~visible, outside)
        hknown, hinside, _ = legacy.support_mask(canonical[art], translations[sid], screen, ~visible, outside)
        q = dict(known=qknown, bits=qbits, censored=qcensored,
            exterior=~qinside & visible if outside else np.zeros(screen, bool))
        h = dict(known=hknown, bits=hbits, censored=hcensored,
            exterior=~hinside & visible if outside else np.zeros(screen, bool))
        rows, masses, counts, unknown = legacy.classify(q, h, visible)
        support_hash = subject.array_sha(~unknown)
        frames.append(dict(output_index=index, support_sha256=support_hash, counts=counts,
            query_bits_sha256=subject.array_sha(qbits), held_bits_sha256=subject.array_sha(hbits)))
        keys = set()
        for row, mass in zip(rows, masses, strict=True):
            key = subject._key(row); keys.add(key)
            groups.append(dict(output_index=index, source_id=sid, drawing_id=art,
                query=position.tolist(), held=translations[sid].tolist(), bits=list(key[:2]),
                exterior=list(key[2:]), occurrences=int(mass)))
        known = ~unknown if index % 5 else np.ones(screen, bool)
        if clean and index % 5: known = known | (np.indices(screen)[1] == 1)
        target = native_path.parent/'maps'/f'{index:05d}.npz'; target.parent.mkdir(parents=True, exist_ok=True)
        # Reading this neighboring member with allow_pickle=False would fail.
        np.savez(target, known=known, error=np.array([object()], dtype=object))
        digest = subject.sha(target); bindings[str(target)] = digest
        native_frames.append(dict(output_index=index, source_id=sid, drawing_id=art,
            query_translation=position.tolist(), coincident_original=index % 5 == 0,
            accepted_support_sha256=support_hash, support_sha256=subject.array_sha(known),
            error_map=dict(path='maps/'+target.name, sha256=digest)))
        totals.update(counts)
        admitted[index] = frozenset() if clean or index % 5 == 0 else frozenset(keys)
        queries.append((index, source, background, position, visible))
    geometry_path = root/'v3/geometry.npz'; geometry_path.parent.mkdir()
    np.savez(geometry_path, translations=translations, drawing_ids=roster,
        train_xy=np.array([object()], dtype=object))
    bindings[str(geometry_path)] = subject.sha(geometry_path)
    population = dict(status='all_patterns_and_anchor_geometry_frozen', key='entry-'+fit['condition'],
        policy=legacy.POLICY, source_hashes=hashes, source_roster=identities,
        source_patterns_select_on_null_residual_values=False,
        spec=dict(key='entry-'+fit['condition'], condition=fit['condition'], fixture_kwargs=fit['fixture_kwargs'],
            source_hashes=hashes, outside_known=fit['outside_known'],
            expected_canonical_support_hashes=[r['support_sha256'] for r in frames],
            expected_accepted_support_hashes=[r['support_sha256'] for r in frames]),
        groups=groups, frames=frames, totals=dict(totals),
        geometry=dict(path=geometry_path.name, sha256=bindings[str(geometry_path)]))
    native = dict(status='complete', scene_id='entry', condition=fit['condition'],
        source_hashes=hashes, fixture_kwargs=fit['fixture_kwargs'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), frames=native_frames)
    population_path = root/'v3/population.json'
    bindings[str(population_path)] = write(population_path, population)
    bindings[str(native_path)] = write(native_path, native)
    return SimpleNamespace(root=root, prepared=prepared, tables=tables, population=population, native=native,
        population_path=population_path, native_path=native_path, bindings=bindings, admitted=admitted,
        queries=queries, observations=observations)


def construct(data, **changes):
    arguments = dict(v3_population=(data.population_path, data.population),
        v26_reference=(data.native_path, data.native), bindings=data.bindings,
        admitted=data.admitted, binary_visibility_confirmed=True)
    arguments.update(changes)
    return subject.PairedMeanMembership(data.prepared, data.tables, **arguments)


def frame(join, query):
    index, original, background, position, visible = query
    return join.join_frame(index, original, background, position, unoccluded=visible)


def republish(data):
    data.bindings[str(data.population_path)] = write(data.population_path, data.population)
    data.bindings[str(data.native_path)] = write(data.native_path, data.native)


class PairedMeanMembershipTests(unittest.TestCase):
    def test_all121_all49_exact_membership_and_lazy_known_only_access(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); join = construct(data)
            selected = 0
            with patch.object(ObservedContextMeans, 'compose_pair', side_effect=AssertionError('no composed image')):
                for query in data.queries:
                    result = frame(join, query)
                    index = query[0]; report = result.report
                    self.assertEqual(report['v3_counts'], data.population['frames'][index]['counts'])
                    self.assertEqual(sum(report['reason_counts'].values()), 28)
                    self.assertEqual(sum(g['selected_occurrences'] for g in report['groups']),
                        int(result.arrays['admitted'].sum()))
                    self.assertTrue(all(not value.flags.writeable for value in result.arrays.values()))
                    if index % 5 == 0: self.assertFalse(result.arrays['admitted'].any())
                    else: np.testing.assert_array_equal(result.arrays['admitted'], result.arrays['v3_eligible'])
                    selected += report['selected_occurrences']
            complete = join.finish()
            self.assertGreater(selected, 0)
            self.assertEqual(complete['selected_by_time'], dict(original=0, intermediate=selected))
            self.assertEqual((complete['frames'], complete['original_fingerprints_verified']), (121, 49))
            self.assertFalse(complete['error_array_access'])
            self.assertFalse(complete['query_image_composed'])
            with self.assertRaises(ValueError): join.finish()

    def test_clean_noops_still_retain_all_population_groups(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp), clean=True); join = construct(data)
            mass = 0
            for query in data.queries:
                result = frame(join, query)
                self.assertFalse(result.arrays['admitted'].any())
                self.assertEqual(result.report['reason_counts']['clean_disabled'], 28)
                mass += sum(group['v3_occurrences'] for group in result.report['groups'])
            self.assertEqual(mass, data.population['totals']['eligible'])
            self.assertEqual(join.finish()['selected_by_time'], dict(original=0, intermediate=0))

    def test_subset_decisions_keep_nonadmitted_groups_and_pixels(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); all_decisions = data.admitted
            data.admitted = {i: frozenset() for i in range(121)}
            join = construct(data); counts = 0
            for query in data.queries:
                result = frame(join, query)
                self.assertFalse(result.arrays['admitted'].any())
                if query[0] % 5:
                    counts += result.report['reason_counts']['not_admitted']
                    self.assertTrue(all(not group['admitted'] for group in result.report['groups']))
            self.assertGreater(counts, 0); join.finish()
            data.admitted = all_decisions
            index = next(i for i, keys in all_decisions.items() if keys)
            data.admitted[index] = frozenset({(1 << 48, 1 << 48, False, False)})
            with self.assertRaises(ValueError): construct(data)

    def test_all_mask_bindings_are_required_before_any_query(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            del data.bindings[str(data.native_path.parent/'maps/00120.npz')]
            with patch.object(ObservedContextMeans, 'query', side_effect=AssertionError('too early')):
                with self.assertRaisesRegex(ValueError, 'all121 bound'): construct(data)

    def test_report_path_cannot_replace_an_inherited_source_binding(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            inherited = dict(data.prepared.input_bindings)
            data.prepared = replace(data.prepared, input_bindings=inherited)
            data.population_path = data.root/'source.json'
            data.population['geometry']['path'] = 'v3/geometry.npz'
            republish(data)
            with patch.object(ObservedContextMeans, 'query', side_effect=AssertionError('too early')):
                with self.assertRaises(ValueError): construct(data)
            self.assertEqual(dict(data.prepared.input_bindings), inherited)

    def test_changed_report_between_source_check_and_merge_is_a_conflict(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            data.prepared = replace(data.prepared, input_bindings=dict(data.prepared.input_bindings))
            original = subject._bound_record
            def replace_original(item, bindings):
                if item[0] == data.population_path:
                    data.population_path = data.root/'source.json'
                    data.population['geometry']['path'] = 'v3/geometry.npz'
                    bindings[str(data.population_path)] = write(data.population_path, data.population)
                    item = data.population_path, data.population
                return original(item, bindings)
            with patch.object(subject, '_bound_record', side_effect=replace_original):
                with self.assertRaisesRegex(ValueError, 'conflicting'): construct(data)

    def test_full_query_and_held_hash_corruption_refuses_even_on_anchor(self):
        for field in ('query_bits_sha256', 'held_bits_sha256'):
            with self.subTest(field=field), TemporaryDirectory() as temp:
                data = fixture(Path(temp)); data.population['frames'][0][field] = 'f'*64; republish(data)
                join = construct(data)
                with self.assertRaisesRegex(ValueError, 'context-bit correspondence'): frame(join, data.queries[0])
                with self.assertRaises(ValueError): frame(join, data.queries[0])

    def test_changed_known_member_rejects_even_when_container_is_rebound(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); path = data.native_path.parent/'maps/00000.npz'
            np.savez(path, known=np.zeros((4, 7), bool), error=np.array([object()], dtype=object))
            digest = subject.sha(path); data.bindings[str(path)] = digest
            data.native['frames'][0]['error_map']['sha256'] = digest; republish(data)
            join = construct(data)
            with self.assertRaisesRegex(ValueError, 'known-only mask'): frame(join, data.queries[0])

    def test_same_group_masses_cannot_hide_a_per_pixel_context_permutation(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); selected = None
            for item in data.queries:
                index, original, background, position, visible = item
                if not index % 5: continue
                table = data.tables[original.drawing_id]
                q = table.query(background, position, unoccluded=visible)
                h = table.query(original.background, original.local_to_screen[:2, 2], unoccluded=original.unoccluded)
                with np.load(data.native_path.parent/'maps'/f'{index:05d}.npz', allow_pickle=False) as archive:
                    known = archive['known']
                points = np.argwhere(~known & q.available & h.available & ~h.exterior)
                seen = {}
                for point in points:
                    y, x = map(int, point)
                    key = (int(q.source_bits[y, x]), int(h.source_bits[y, x]),
                        bool(q.exterior[y, x]), bool(h.exterior[y, x]))
                    seen.setdefault(key, (y, x))
                if len(seen) >= 2:
                    selected = index, list(seen.values())[:2], q, h
                    break
            self.assertIsNotNone(selected, 'synthetic scene must contain distinct movable context groups')
            index, (first, second), q, h = selected
            def keys(q, h):
                return Counter(zip(q.source_bits.flat, h.source_bits.flat,
                    q.exterior.flat, h.exterior.flat, strict=True))
            def swapped(value):
                changes = {}
                for name in ('source_bits', 'count', 'censored', 'exterior', 'available', 'mean'):
                    array = getattr(value, name).copy()
                    array[first], array[second] = array[second].copy(), array[first].copy()
                    changes[name] = array
                return replace(value, **changes)
            self.assertEqual(keys(q, h), keys(swapped(q), swapped(h)))
            join = construct(data)
            for item in data.queries[:index]: frame(join, item)
            real = ObservedContextMeans.query
            def corrupt(table, *args, **kwargs): return swapped(real(table, *args, **kwargs))
            with patch.object(ObservedContextMeans, 'query', corrupt):
                with self.assertRaisesRegex(ValueError, 'context-bit correspondence'):
                    frame(join, data.queries[index])

    def test_geometry_and_group_identity_corruption_refuse(self):
        for mode in ('query', 'held', 'mass', 'duplicate', 'art', 'v26_position', 'source_geometry'):
            with self.subTest(mode=mode), TemporaryDirectory() as temp:
                data = fixture(Path(temp)); group = data.population['groups'][0]
                if mode in ('query', 'held'): group[mode][0] += 1
                elif mode == 'mass': group['occurrences'] += 1
                elif mode == 'duplicate': data.population['groups'].insert(0, dict(group))
                elif mode == 'art': group['drawing_id'] = 'b' if group['drawing_id'] == 'a' else 'a'
                elif mode == 'v26_position': data.native['frames'][0]['query_translation'][0] += 1
                else:
                    path = data.population_path.parent/'geometry.npz'
                    positions = data.prepared.matrices[:, :2, 2].astype(np.int64); positions[48, 0] += 1
                    np.savez(path, translations=positions, drawing_ids=np.array(data.prepared.identities))
                    digest = subject.sha(path); data.bindings[str(path)] = digest
                    data.population['geometry']['sha256'] = digest
                republish(data)
                with self.assertRaises(ValueError): construct(data)

    def test_held_self_is_required_on_censored_fully_supported_anchor(self):
        for censored in (False, True):
            with self.subTest(censored=censored), TemporaryDirectory() as temp:
                data = fixture(Path(temp), censored=censored); join = construct(data)
                original_query = ObservedContextMeans.query
                def corrupt(table, *args, **kwargs):
                    result = original_query(table, *args, **kwargs)
                    bits = result.source_bits.copy(); bits[1, 0] &= ~np.uint64(1)
                    return replace(result, source_bits=bits)
                with patch.object(ObservedContextMeans, 'query', corrupt):
                    with self.assertRaisesRegex(ValueError, 'own source membership'): frame(join, data.queries[0])

    def test_signed_zero_and_supplied_query_registration_are_exact(self):
        for mode in ('background', 'position'):
            with self.subTest(mode=mode), TemporaryDirectory() as temp:
                data = fixture(Path(temp)); join = construct(data); query = list(data.queries[0])
                if mode == 'background':
                    query[2] = query[2].copy(); query[2][1, 0, 0] = np.float32(-0.0)
                    self.assertTrue(np.array_equal(query[2], data.queries[0][2]))
                else: query[3] = query[3]+[1, 0]
                with self.assertRaises(ValueError): frame(join, query)

    def test_exterior_contract_changes_and_unavailable_sides_stay_explicit(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp), outside=False); join = construct(data); unavailable = 0
            for query in data.queries:
                result = frame(join, query)
                self.assertFalse(result.arrays['query_exterior'].any())
                self.assertFalse(result.arrays['held_exterior'].any())
                unavailable += result.report['reason_counts']['query_missing']
            self.assertGreater(unavailable, 0); join.finish()
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); data.population['spec']['outside_known']['a'] = False; republish(data)
            with self.assertRaises(ValueError): construct(data)

    def test_clean_anchor_decisions_resource_and_binary_contract_refuse(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            with self.assertRaisesRegex(ValueError, 'resource limit'): construct(data, maximum_working_bytes=1)
            with self.assertRaises(ValueError): construct(data, binary_visibility_confirmed=False)
            key = next(iter(next(keys for keys in data.admitted.values() if keys)))
            data.admitted[0] = frozenset({key})
            with self.assertRaises(ValueError): construct(data)
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp), clean=True)
            group = next(g for g in data.population['groups'] if g['output_index'] % 5)
            data.admitted[group['output_index']] = frozenset({(*group['bits'], *group['exterior'])})
            with self.assertRaises(ValueError): construct(data)

    def test_original_table_pixels_visibility_and_complete_clock_are_required(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); table = data.tables['a']; image = table.image.copy(); image[0, 0, 2, 0] += 1
            data.tables['a'] = replace(table, image=image); join = construct(data)
            with self.assertRaisesRegex(ValueError, 'pixel row'): frame(join, data.queries[0])
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); join = construct(data)
            with self.assertRaises(ValueError): frame(join, data.queries[1])
            with self.assertRaises(ValueError): join.finish()

    def test_private_tables_and_decisions_do_not_follow_later_caller_mutation(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); join = construct(data)
            data.admitted.clear()
            object.__setattr__(data.tables['a'], 'image', data.tables['a'].image+np.float32(7))
            data.tables['a'] = data.tables['b']
            result = frame(join, data.queries[0])
            self.assertEqual(result.output_index, 0)
            with self.assertRaises(ValueError): result.arrays['query_bits'][0, 0] = 1
            report = result.report; report['source_id'] = 99
            self.assertEqual(result.report['source_id'], 0)
            with self.assertRaises(ValueError): join.finish()

    def test_query_context_is_snapshotted_before_mean_calls(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); join = construct(data)
            query = list(data.queries[0]); query[2] = query[2].copy(); query[4] = query[4].copy()
            expected_background, expected_visibility = subject.array_sha(query[2]), subject.array_sha(query[4])
            original = ObservedContextMeans.query
            calls = []
            def changed(table, *args, **kwargs):
                if not calls:
                    query[2][:] = 77
                    query[4][:] = False
                calls.append(1)
                return original(table, *args, **kwargs)
            with patch.object(ObservedContextMeans, 'query', changed):
                result = frame(join, query)
            self.assertEqual(result.report['query_background_sha256'], expected_background)
            self.assertEqual(result.report['query_visibility_sha256'], expected_visibility)

    def test_empty_stencil_hash_preserves_dtype_and_empty_shape(self):
        import hashlib
        empty = np.empty((0, 2), np.int64)
        self.assertEqual(subject._stencil_hash(empty),
            hashlib.sha256(empty.dtype.str.encode()+str(empty.shape).encode()).hexdigest())
        full = np.zeros((2, 2), np.int64)
        self.assertEqual(subject._stencil_hash(full), subject.array_sha(full))

    def test_late_input_mutation_prevents_completion(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); join = construct(data)
            for query in data.queries: frame(join, query)
            data.population_path.write_text('{}')
            with self.assertRaises(ValueError): join.finish()


if __name__ == '__main__':
    unittest.main()
