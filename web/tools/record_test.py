"""tools/record.py's readings (flags1 F1) with plain python3, no torch: the packing, the files' checks against the run,
the refusals, and the golden record of run 1908 against the record made without readings.

  python3 tools/record_test.py   ($CADENCE_POLICY_GOLDEN: also the 283 policy files of 7 Dec packed)
"""
import copy
import importlib.util
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import record as R  # noqa: E402

GOLDEN = Path(__file__).parent.parent / 'tests' / 'golden'
DEFAULT = {'edge': 'skip', 'blob': 'skip', 'stuck': 'skip', 'torn': 'skip', 'carried': 'skip', 'dragged': 'skip', 'edge_deep': 8,
           'fill': 'own', 'ends': False, 'held_share': 0.5, 'held_run': 1000000000, 'drag_everywhere': False}
RUN = '1908-20261212-1315-mushoku-tensei-s2-01-0000-whole-episode-6ba9f99-default'
ROW = {'made up': 0.0, 'moved': 0.25, 'repetition': 0.5, 'blob': 1, 'ghost': 0.5, 'ghost blob': 2, 'stuck': 0.5, 'stuck blob': 3,
       'torn blob': 4, 'torn twice': 9, 'carried blob': 5, 'carried lasting': 9, 'border blob': 6, 'held back': 0.5, 'held back twice': 0.5}


def piece(side, depth, reading, mismatch):
    return {'m': 1, 'side': side, 'start': 0, 'depth': depth, 'reading': reading, 'mismatch': mismatch}


def edge(t, most=0, pieces=()):
    return {'t': t, 'bare': {'most': most, 'count': most * 2, 'depth': 3 if most else 0, 'deepest': 9}, 'pieces': list(pieces)}


def doc(tau=2.0):
    """A policy file of 4 outputs at -0.4, 0, 0.4, 0.8 of shot 7 (frames 100 to 102)."""
    ts = [-0.4, 0.0, 0.4, 0.8]
    return {
        'commit': '6ba9f99', 'run': RUN, 'shot': 7, 'frames': [100, 102], 'count': 3, 'policy': {'name': 'default', **DEFAULT},
        'instants': ts, 'instants hex': [t.hex() for t in ts],
        'level-free': {'tau': tau, 'rows': [{'t': t, **ROW, 'made up': 0.01 * k} for k, t in enumerate(ts) if t != int(t)],
                       'edges': [edge(-0.4, 15, [piece(0, 4, None, 9.0), piece(1, 4, 1.0, 9.0), piece(2, 4, 1.5, 2.0)]),
                                 edge(0.4, 16), edge(0.8, 0, [piece(3, 2, 1.5, 2.5)])],
                       'changes': None},
        'decision': {'mode': 'moved', 'why': ['one moving image'], 'held': [{'t': 0.4, 'whole': False, 'why': 'a block'}],
                     'local': False, 'fell back': False, 'fallback': None, 'attempts': [['moved', 4]], 'written': []},
    }


def shot(**over):
    s = {'shot': 7, 'frames': [100, 102], 'mode': 'moved', 'why': ['one moving image'], 'held': [0.4], 'held why': ['a block'],
         'fell back': False, 'tracks': []}
    return s | over


class Packing(unittest.TestCase):
    def test_the_form(self):
        r = R.packed(doc())
        self.assertEqual(r['tau'], 2.0)
        self.assertEqual(r['changes'], [])
        # -0.4: its bare block is 15 (not over BARE): 0; of its pieces none can flag (no reading, 1.0 not over OFF,
        # mismatch 2.0 not over SEEN x tau 2.0): only the counts
        self.assertEqual(r['outputs'][0], [[0.0, 0.25, 1, 3, 4, 5, 6]])
        self.assertEqual(r['outputs'][1], [0])
        self.assertEqual(r['outputs'][2], [[0.02, 0.25, 1, 3, 4, 5, 6], [16, 32, 3], []])
        self.assertEqual(r['outputs'][3], [[0.03, 0.25, 1, 3, 4, 5, 6], 0, [[3, 2, 1.5, 2.5]]])

    def test_tau_none_reads_as_0_and_changes_as_written(self):
        d = doc(None)
        d['level-free']['changes'] = [[1, 12, 0]]
        r = R.packed(d)
        self.assertIsNone(r['tau'])
        self.assertEqual(r['outputs'][0], [[0.0, 0.25, 1, 3, 4, 5, 6], 0, [[2, 4, 1.5, 2.0]]])
        self.assertEqual(r['changes'], [[1, 12, 0]])

    def test_a_file_whose_rows_are_not_its_instants_stops(self):
        for change, words in (
                (lambda lf: lf['rows'].pop(), 'a row or an edge at no instant'),
                (lambda lf: lf['rows'].append({'t': 0.0, **ROW}), 'a row or an edge at no instant'),
                (lambda lf: lf['edges'].append(edge(1.2)), 'a row or an edge at no instant'),
                (lambda lf: lf['rows'].append(dict(lf['rows'][0])), 'an instant is read twice'),
                (lambda lf: lf['edges'].append(edge(0.4)), 'an instant is read twice')):
            d = doc()
            change(d['level-free'])
            with self.assertRaises(SystemExit) as e:
                R.packed(d)
            self.assertIn(words, str(e.exception))
            self.assertTrue(str(e.exception).startswith('1908-7: '))


class Files(unittest.TestCase):
    def test_a_file_of_this_run_and_decision_has_no_difference(self):
        self.assertEqual(R.file_differences(doc(), shot(), RUN, '6ba9f99', [-0.4, 0.0, 0.4, 0.8], DEFAULT), [])

    def test_each_difference_is_named_with_both_values(self):
        own = [-0.4, 0.0, 0.4, 0.8]
        for change, words in (
                (lambda d, s: d.update(run='1901-x'), "run: the file '1901-x', the run"),
                (lambda d, s: d.update(shot=8), 'shot: the file 8, the run 7'),
                (lambda d, s: d.update(frames=[100, 103]), 'frames: the file [100, 103], the run [100, 102]'),
                (lambda d, s: d.update(count=4), 'count: the file 4, the run 3'),
                (lambda d, s: d.update(commit='b5ce0ca'), "commit: the file 'b5ce0ca', the run '6ba9f99'"),
                (lambda d, s: d['policy'].update(edge_deep=4), 'policy: the file'),
                (lambda d, s: d['policy'].update(name='today'), 'policy: the file'),
                (lambda d, s: d['instants'].__setitem__(0, -0.4000000000000001), 'instants: the file has 4, the record 4, not the same to the bit'),
                (lambda d, s: d['decision'].update(mode='repeat'), "mode: the file 'repeat', the run 'moved'"),
                (lambda d, s: s.update(mode='repeat'), "mode: the file 'moved', the run 'repeat'"),
                (lambda d, s: d['decision']['why'].append('moved ruled out: x'), 'why: the file'),
                (lambda d, s: d['decision'].update({'fell back': True}), 'fell back: the file True, the run False'),
                (lambda d, s: s.pop('fell back'), 'fell back: the file False, the run None'),
                (lambda d, s: d['decision']['held'][0].update(why='another'), "held: the file [[0.4, 'another']], the run [[0.4, 'a block']]"),
                (lambda d, s: s.update(held=[0.4, 0.8], **{'held why': ['a block', 'a piece']}), 'held: the file'),
                (lambda d, s: d['decision']['held'].clear(), "held: the file [], the run [[0.4, 'a block']]")):
            d, s = doc(), shot()
            change(d, s)
            got = R.file_differences(d, s, RUN, '6ba9f99', own, DEFAULT)
            self.assertEqual(len(got), 1, (words, got))
            self.assertTrue(got[0].startswith(words), (words, got))

    def test_a_refused_shot_is_held_to_its_mode_why_fallback_and_held_where_the_run_kept_one(self):
        # f1-repair: shots.json keeps `held` for every attempt of 12 Dec (42 refused, 26 with outputs held), and the files
        # agree on all 283 of 7 Dec (out/agents/f1-repair/heldcheck.py): a refused shot's held is held to it too
        own, why = [-0.4, 0.0, 0.4, 0.8], ['one moving image', 'moved ruled out: x']
        d, s = doc(), shot(mode='repeat', why=why)
        d['decision'] |= {'mode': 'repeat', 'why': why}
        self.assertEqual(R.file_differences(d, s, RUN, '6ba9f99', own, DEFAULT), [])
        s |= {'held': [], 'held why': []}
        self.assertEqual(R.file_differences(d, s, RUN, '6ba9f99', own, DEFAULT), ["held: the file [[0.4, 'a block']], the run []"])
        d['decision']['held'].clear()
        self.assertEqual(R.file_differences(d, s, RUN, '6ba9f99', own, DEFAULT), [])
        # a shot whose run kept no `held` (none of the seven runs) is not held to the file's
        del s['held'], s['held why']
        d['decision']['held'] = [{'t': 0.8, 'whole': False, 'why': 'x'}]
        self.assertEqual(R.file_differences(d, s, RUN, '6ba9f99', own, DEFAULT), [])
        # (the verification of F1) a MOVED shot is held to its held list even where the run kept no `held` key
        moved = shot(mode='moved', why=['one moving image'])
        moved.pop('held', None), moved.pop('held why', None)
        d['decision'] |= {'mode': 'moved', 'why': ['one moving image']}
        self.assertEqual(R.file_differences(d, moved, RUN, '6ba9f99', own, DEFAULT), ["held: the file [[0.8, 'x']], the run []"])
        # and more held instants than words in the run is a difference though the file equals the shorter list
        d['decision']['held'] = [{'t': 0.4, 'whole': False, 'why': 'a block'}]
        s |= {'held': [0.4, 0.8], 'held why': ['a block']}
        self.assertEqual(len(R.file_differences(d | {'decision': d['decision'] | {'mode': 'repeat', 'why': why}}, s, RUN, '6ba9f99', own, DEFAULT)), 1)

    def test_the_files_are_the_attempts(self):
        summary = {'shots': [{'shot': 0, 'why': ['short'], 'mode': 'repeat'}, {'shot': 1, 'why': ['x: one moving image'], 'mode': 'moved'},
                             {'shot': 2, 'why': ['x: one moving image', 'moved ruled out: y'], 'mode': 'repeat'},
                             # its first reason has the words but does not END with them: not an attempt
                             {'shot': 3, 'why': ['one moving image, but too short'], 'mode': 'repeat'}]}
        self.assertEqual(R.files_of({1: 'a', 2: 'b'}, RUN, summary), {1: 'a', 2: 'b'})
        for docs in ({1: 'a'}, {1: 'a', 2: 'b', 0: 'c'}, {1: 'a', 2: 'b', 3: 'd'}):
            with self.assertRaises(SystemExit) as e:
                R.files_of(docs, RUN, summary)
            self.assertIn('where it has 2 attempts', str(e.exception))
        stray = copy.deepcopy(summary)
        stray['shots'][0]['mode'] = 'moved'
        with self.assertRaises(SystemExit) as e:
            R.files_of({1: 'a', 2: 'b'}, RUN, stray)
        self.assertIn('moved shot 0, which is not a moved attempt', str(e.exception))


class Tau(unittest.TestCase):
    # the file's tau (codes) against the tracks made now (evaluate.noise, 0 to 1): with the briefs, all the proof a
    # refused attempt's tracks have (f1-repair: out of record_main's torch path, so the Mac tests it)
    def test_within_1e_9_codes_it_passes_beyond_it_stops_and_none_skips(self):
        d = doc(2.0)
        self.assertIsNone(R.tau_difference(d, {'tau': 2.0 / 255}))
        self.assertIsNone(R.tau_difference(d, {'tau': (2.0 + 0.9e-9) / 255}))
        self.assertIsNone(R.tau_difference(d, {'tau': (2.0 - 0.9e-9) / 255}))
        for tau in ((2.0 + 2e-9) / 255, (2.0 - 2e-9) / 255, 2.0, 0.0):
            got = R.tau_difference(d, {'tau': tau})
            self.assertIsNotNone(got, tau)
            self.assertIn('"file tau": 2.0', got)
        # a file with no tau (no reading measured one): only the briefs prove the tracks
        self.assertIsNone(R.tau_difference(doc(None), {'tau': 0.5}))

    def test_tracks_with_no_lead_that_moves_stop(self):
        for d in (doc(2.0), doc(None)):
            self.assertIn('"tau now x 255": null', R.tau_difference(d, None))
            self.assertIn('"tau now x 255": null', R.tau_difference(d, False))


class Refusals(unittest.TestCase):
    def test_a_run_that_cannot_carry_the_files_readings_is_refused_in_one_line(self):
        self.assertIsNone(R.refusal(dict(DEFAULT), DEFAULT))
        self.assertIn('no policy', R.refusal(None, DEFAULT))
        self.assertIn('changes the pictures', R.refusal(DEFAULT | {'fill': 'neighbour'}, DEFAULT))
        self.assertIn('changes the pictures', R.refusal(DEFAULT | {'ends': True}, DEFAULT))
        self.assertIn('not DEFAULT', R.refusal(DEFAULT | {'edge': 'keep'}, DEFAULT))
        for words in (R.refusal(None, DEFAULT), R.refusal(DEFAULT | {'ends': True}, DEFAULT), R.refusal(DEFAULT | {'edge': 'keep'}, DEFAULT)):
            self.assertNotIn('\n', words)


class Case(unittest.TestCase):
    def test_case_keeps_the_neighbours_fill_by_default_and_accepts_own(self):
        self.assertEqual(R.case_options(['40', '44']), ([40, 44], 'neighbour'))
        self.assertEqual(R.case_options(['45', '--fill', 'own']), ([45], 'own'))
        self.assertEqual(R.case_options(['--fill', 'neighbour', '826']), ([826], 'neighbour'))
        with redirect_stderr(StringIO()):
            for args in [[], ['--fill', 'own'], ['40', '--fill'], ['40', '--fill', 'unknown']]:
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    R.case_options(args)

    @unittest.skipUnless(hasattr(R, 'torch'), 'the map check needs torch')
    def test_fill_map_checks_the_frame_and_the_side_of_every_take(self):
        torch = R.torch
        side = torch.tensor([[0, 2, 2, 1], [0, -1, -1, 1]])
        came = torch.tensor([[127, -1, -1, 2], [127, -128, -128, 2]])
        takes = [(3, 2, side == 2), (6, 1, side == 1)]
        R.check_fills(came, side, 1, 4, 4.2, takes)
        for bad, own in [(takes[:1], 1), (takes, 2), (takes + takes, 1),
                         ([(3, 2, side == 2), (6, 3, side == 1)], 1),
                         ([(3, 2, side == 2), (7, 1, side == 1)], 1)]:
            with self.subTest(own=own), self.assertRaises(AssertionError):
                R.check_fills(came, side, own, 4, 4.2, bad)


class Card(unittest.TestCase):
    def test_the_allocator_grows_its_segments_before_torch_is_imported(self):
        # f1-repair: run 1911's shot 47 (356 frames) passed the 7.5 GiB by fragmentation without it
        import subprocess
        env = {k: v for k, v in os.environ.items() if k != 'PYTORCH_CUDA_ALLOC_CONF'}
        code = ('import sys, os; sys.path.insert(0, sys.argv[1]); sys.modules["torch"] = None; import record; '
                'print(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))')
        got = subprocess.run([sys.executable, '-c', code, str(Path(R.__file__).parent)], env=env, capture_output=True, text=True)
        self.assertEqual(got.stdout.strip(), 'expandable_segments:True', got.stderr)


def browser_policy() -> list[str]:
    """The names of web/src/record/index.ts POLICY, in order: its parsePolicy refuses any other (`has an unknown field`)."""
    source = (Path(__file__).parent.parent / 'src' / 'record' / 'index.ts').read_text()
    checks = source.split('export const CHECKS = [', 1)[1].split(']', 1)[0]
    rest = source.split('const POLICY = [...CHECKS, ', 1)[1].split(']', 1)[0]
    return [k.strip().strip("'") for k in (checks + ',' + rest).split(',') if k.strip()]


class OlderSnapshot(unittest.TestCase):
    def test_a_snapshot_without_written_writes_every_field_and_one_without_a_policy_none(self):
        import dataclasses
        import types
        Policy = dataclasses.make_dataclass('Policy', [(k, type(v), dataclasses.field(default=v)) for k, v in DEFAULT.items()],
                                            frozen=True)
        cli = types.SimpleNamespace(DEFAULT=Policy())
        self.assertEqual(R.default_policy(cli), DEFAULT)
        self.assertEqual(R.policy_document(cli, 'default', cli.DEFAULT), {'name': 'default', **DEFAULT})
        self.assertEqual(R.default_policy(object()), {})


@unittest.skipUnless(importlib.util.find_spec('torch'), 'the reference needs torch (../run)')
class TheReferencesDefault(unittest.TestCase):
    """The reference of this tree (src): since still1 (19 Dec) cli.Policy has 14 fields where a DEFAULT run writes 12
    (`cli.written`: `still` and `apart_share` only where they differ from DEFAULT). Read through `asdict`, --readings
    refused every run, --regate wrote a policy the browser's parsePolicy refuses, and analysis.py `policy` wrote files
    that policy-real.test.ts and file_differences refuse."""

    @classmethod
    def setUpClass(cls):
        cls.src = str(Path(__file__).resolve().parents[2] / 'src')
        cls.cli = R.load(cls.src)[0]

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())) / RUN
        self.folder.mkdir()
        self.shots = self.folder / 'shots.json'
        self.record = self.folder / 'record.json'
        self.argv = [str(self.shots), self.src, str(self.record), '--commit', '6ba9f99']
        self.summary = {'fps in': '24000/1001', 'fps out': '60000/1001', 'outputs': 20, 'video': 'pan.mkv',
                        'shots': [shot(shot=0, frames=[0, 7], held=[], **{'held why': []})]}
        self.shots.write_text(json.dumps(self.summary))
        (self.folder / 'run.json').write_text(json.dumps({'settings': {'policy': self.cli.written(self.cli.DEFAULT)}}))

    def test_readings_accepts_a_default_run_before_looking_for_its_policy_files(self):
        with self.assertRaisesRegex(SystemExit, '0 policy files .* where it has 1 attempts'):
            R.record_main([*self.argv, '--readings', str(self.folder)])

    def test_a_browser_record_cannot_recreate_a_local_still_repair(self):
        (self.folder / 'run.json').write_text(json.dumps({'settings': {'policy': DEFAULT | {'still': 'local'}}}))
        for flags in ([], ['--readings', str(self.folder)]):
            with patch.object(R.torch, 'cuda'), patch.object(R, 'shot_frames', side_effect=AssertionError) as decode:
                with self.assertRaisesRegex(SystemExit, 'still=local'):
                    R.record_main([*self.argv, *flags])
                decode.assert_not_called()
                self.assertFalse(self.record.exists())

    def test_regate_writes_the_browser_policy_even_if_the_old_run_had_a_different_one(self):
        (self.folder / 'run.json').write_text(json.dumps({'settings': {'policy': self.cli.written(self.cli.TODAY)}}))
        self.summary['shots'][0].update(mode='repeat', why=['still'])
        self.shots.write_text(json.dumps(self.summary))
        with patch.object(R.torch, 'cuda'), redirect_stdout(StringIO()):
            R.record_main([*self.argv, '--regate'])
        self.assertEqual(json.loads(self.record.read_text())['policy'], DEFAULT)

    def test_policy_case_writes_the_same_fields_as_the_run(self):
        import analysis
        from cadence import episode, synth, tracks
        pan = synth.make('pan', (128, 192), 8, device='cpu')
        self.summary['shots'][0]['tracks'] = [episode._brief(track) for track in pan.tracks]
        self.shots.write_text(json.dumps(self.summary))
        with (patch.object(R.torch.cuda, 'get_device_properties'), patch.object(R.torch.cuda, 'set_per_process_memory_fraction'),
              patch.object(R, 'shot_frames', return_value=pan.frames), patch.object(tracks, 'candidates'),
              patch.object(tracks, 'estimate', return_value=pan.tracks), redirect_stdout(StringIO())):
            analysis.policy_case(self.src, '6ba9f99', str(self.folder), str(self.folder), ['0'])
        file = self.folder / 'gate' / f'{RUN[:4]}-0' / 'policy-default.json'
        self.assertEqual(json.loads(file.read_text())['policy'], {'name': 'default', **DEFAULT})

    def test_is_the_policy_a_default_run_writes_and_is_not_refused(self):
        self.assertEqual(R.default_policy(self.cli), DEFAULT)
        self.assertIsNone(R.refusal(dict(DEFAULT), R.default_policy(self.cli)))

    def test_a_policy_document_of_default_and_today_has_the_fields_of_before_and_passes_the_files_check(self):
        cli = self.cli
        for name, policy in (('default', cli.DEFAULT), ('today', cli.TODAY)):
            self.assertEqual(list(R.policy_document(cli, name, policy)), ['name', *DEFAULT], name)
        self.assertEqual(R.policy_document(cli, 'today', cli.TODAY)['edge'], 'keep')
        file = doc() | {'policy': R.policy_document(cli, 'default', cli.DEFAULT)}
        self.assertEqual(R.file_differences(file, shot(), RUN, '6ba9f99', [-0.4, 0.0, 0.4, 0.8], R.default_policy(cli)), [])

    def test_a_regate_records_policy_has_exactly_the_browsers_twelve_names(self):
        self.assertEqual(len(browser_policy()), 12)
        self.assertEqual(list(R.default_policy(self.cli)), browser_policy())


ROOT = os.environ.get('CADENCE_POLICY_GOLDEN')


@unittest.skipUnless(ROOT, 'CADENCE_POLICY_GOLDEN is not set')
class Real(unittest.TestCase):
    def test_the_283_files_of_7_dec_pack(self):
        files = sorted((Path(ROOT) / 'real').glob('*/policy-default.json'))
        self.assertEqual(len(files), 283)
        outputs = 0
        for f in files:
            d = json.loads(f.read_text())
            r = R.packed(d)
            self.assertEqual(len(r['outputs']), len(d['instants']))
            outputs += len(r['outputs'])
        # the design's count of the 283's outputs (flags1 design, section 0)
        self.assertEqual(outputs, 65193)


READINGS = GOLDEN / 'record-ep-readings.json'


@unittest.skipUnless(READINGS.exists(), 'no tests/golden/record-ep-readings.json yet')
class Golden(unittest.TestCase):
    def test_without_its_readings_it_is_the_record_made_without_them_to_the_byte(self):
        r = json.loads(READINGS.read_text())
        del r['attempts']
        for s in r['shots']:
            s.pop('tried', None)
            if 'moved' in s:
                del s['moved']['readings']
        self.assertEqual(json.dumps(r, separators=(',', ':')), (GOLDEN / 'record-ep-default.json').read_text())


if __name__ == '__main__':
    unittest.main()
