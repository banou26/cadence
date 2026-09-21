import ast
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from probes.clean_display_envelope import CleanDisplayFamily
from probes.contrast_linear_bounds import BoundedPolytope
from probes.painted_display_envelope import (BETA_ERROR, MAX_PAINT_DEPTH, PAINT_STEP_ERROR,
    PaintedCleanDisplayFamily, outer_witness, paint_slack)


ROOT = Path(__file__).resolve().parents[1]


def source_depth_bounds():
    """Count syntactic worst-case paint calls without executing artwork code."""
    result = {}
    for filename, functions in (
            ('eval/hd_drawing_fixture.py', ('_artwork',)),
            ('eval/multiscene_fixture.py', ('_platform_art', '_desk_art', '_coast_art')),
            ('eval/regression_fixture.py', ('_forest_art', '_courtyard_art'))):
        module = ast.parse((ROOT/filename).read_text())
        for function in (node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in functions):
            assignments = {}
            for node in ast.walk(function):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            assignments.setdefault(target.id, []).append(node.value)
            def cardinality(node):
                if isinstance(node, (ast.List, ast.Tuple)):
                    return len(node.elts)
                if isinstance(node, ast.Name):
                    return max(cardinality(value) for value in assignments[node.id])
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == 'enumerate':
                        return cardinality(node.args[0])
                    if isinstance(node.func, ast.Name) and node.func.id == 'range':
                        return len(range(*(ast.literal_eval(value) for value in node.args)))
                    if isinstance(node.func, ast.Attribute) and node.func.attr == 'linspace':
                        return ast.literal_eval(node.args[2])
                raise AssertionError('unreviewed painter loop cardinality: '+ast.dump(node))
            def count(node):
                if isinstance(node, ast.For):
                    return cardinality(node.iter)*sum(map(count, node.body))+sum(map(count, node.orelse))
                if isinstance(node, ast.If):
                    return max(sum(map(count, node.body)), sum(map(count, node.orelse)))
                if isinstance(node, (ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    raise AssertionError('unreviewed painter dynamic iteration')
                if isinstance(node, ast.Call):
                    name = None
                    if isinstance(node.func, ast.Name) and node.func.id in ('poly', 'line', 'ellipse'):
                        name = 'polygon' if node.func.id == 'poly' else node.func.id
                    elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in ('p', 'painter'):
                        name = node.func.attr
                    if name in ('polygon', 'ellipse'):
                        outline = next((value.value for value in node.keywords if value.arg == 'outline'), None)
                        positional = 2 if name == 'polygon' else 3
                        if outline is None and len(node.args) > positional:
                            outline = node.args[positional]
                        return 1 if isinstance(outline, ast.Constant) and outline.value is False else 2
                    if name in ('line', 'paint', 'apply'):
                        return 1
                    if name not in (None, 'finish', 'xy'):
                        raise AssertionError('unreviewed painter operation '+name)
                return sum(count(child) for child in ast.iter_child_nodes(node))
            result[function.name] = count(function)
    if len(result) != 6:
        raise AssertionError('all six target art constructors required')
    return result


def source_palette_bounds():
    """Inspect only declared target color expressions, never rasterized pixels."""
    result = {}
    for filename, functions in (
            ('eval/hd_drawing_fixture.py', ('_artwork',)),
            ('eval/multiscene_fixture.py', ('_platform_art', '_desk_art', '_coast_art')),
            ('eval/regression_fixture.py', ('_forest_art', '_courtyard_art'))):
        module = ast.parse((ROOT/filename).read_text())
        painter_file = 'eval/hd_drawing_fixture.py' if filename.endswith('hd_drawing_fixture.py') else 'eval/multiscene_fixture.py'
        painter_class = '_Painter' if filename.endswith('hd_drawing_fixture.py') else '_Paint'
        painter_module = ast.parse((ROOT/painter_file).read_text())
        constructor = next(node for node in painter_module.body if isinstance(node, ast.ClassDef) and node.name == painter_class)
        inks = [ast.literal_eval(node.value) for node in ast.walk(constructor)
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Attribute)
                and target.attr == 'ink' for target in node.targets)]
        if len(inks) != 1 or len(inks[0]) != 3 or any(not 0 <= c <= 255 for c in inks[0]):
            raise AssertionError('unreviewed painter initial ink')
        ink = max(inks[0])
        for function in (n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in functions):
            assignments, ranges = {}, {}
            for node in ast.walk(function):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            assignments.setdefault(target.id, []).append(node.value)
                        elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                            for name, value in zip(target.elts, node.value.elts):
                                if isinstance(name, ast.Name):
                                    assignments.setdefault(name.id, []).append(value)
            for node in ast.walk(function):
                if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                        and isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'enumerate'):
                    sequence = node.iter.args[0]
                    choices = assignments[sequence.id] if isinstance(sequence, ast.Name) else [sequence]
                    if not all(isinstance(value, (ast.List, ast.Tuple)) for value in choices):
                        raise AssertionError('unreviewed color-index cardinality')
                    ranges[node.target.elts[0].id] = (0, max(len(value.elts) for value in choices)-1)
            def scalar(node):
                if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                    return node.value, node.value
                if isinstance(node, ast.Name) and node.id in ranges:
                    return ranges[node.id]
                if isinstance(node, ast.BinOp):
                    a, b = scalar(node.left), scalar(node.right)
                    if isinstance(node.op, ast.Add): return a[0]+b[0], a[1]+b[1]
                    if isinstance(node.op, ast.Mult):
                        products = [x*y for x in a for y in b]
                        return min(products), max(products)
                raise AssertionError('unreviewed target color expression: '+ast.dump(node))
            def color(node):
                if isinstance(node, ast.Name):
                    return max(color(value) for value in assignments[node.id])
                if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 3:
                    raise AssertionError('explicit source RGB triplet required')
                values = [scalar(value) for value in node.elts]
                if any(lo < 0 or hi > 255 for lo, hi in values):
                    raise AssertionError('target color outside physical range')
                return max(hi for _, hi in values)
            maximum = ink
            for node in ast.walk(function):
                if isinstance(node, ast.Assign) and any(isinstance(target, ast.Attribute)
                        and target.attr == 'ink' for target in node.targets):
                    maximum = max(maximum, color(node.value))
                if not isinstance(node, ast.Call): continue
                name = None
                if isinstance(node.func, ast.Name) and node.func.id in ('poly', 'line', 'ellipse'):
                    name = node.func.id
                elif (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in ('p', 'painter')):
                    name = node.func.attr
                if name not in ('poly', 'polygon', 'line', 'ellipse', 'apply', 'paint'): continue
                index = 2 if name == 'ellipse' else 1
                value = next((item.value for item in node.keywords if item.arg == 'color'), None)
                if value is None and len(node.args) > index: value = node.args[index]
                if value is not None and not (isinstance(value, ast.Constant) and value.value is None):
                    maximum = max(maximum, color(value))
            result[function.name] = maximum
    return result


def paint(p, alpha, coverage, foreground):
    transmission = np.float32(1)-coverage
    return (np.float32(np.float32(coverage[..., None]*foreground)+np.float32(transmission[..., None]*p)),
        np.float32(coverage+np.float32(transmission*alpha)))


def native(p, alpha, background):
    return np.clip(np.float32(p+np.float32((np.float32(1)-alpha)*background)), 0, 255)


def family(background, image, depth):
    return PaintedCleanDisplayFamily(np.asarray(background, np.float32), np.asarray(image, np.float32),
        True, 'independent clean test', depth, True, 'independently bounded synthetic paint recurrence')


def contains(polytope, point):
    point = [Fraction.from_float(float(v)) for v in point]
    return (all(Fraction.from_float(float(lo)) <= value <= Fraction.from_float(float(hi))
                for lo, value, hi in zip(polytope.lower, point, polytope.upper))
        and all(sum((Fraction.from_float(float(c))*v for c, v in zip(row, point)), Fraction())
            <= Fraction.from_float(float(rhs)) for row, rhs in zip(polytope.matrix, polytope.rhs)))


class PaintedDisplayEnvelopeTests(unittest.TestCase):
    def test_exact_depth_constants_and_independent_model_contract(self):
        self.assertEqual(PAINT_STEP_ERROR, Fraction(767, 2**24))
        self.assertLess(paint_slack(MAX_PAINT_DEPTH), 1)
        for depth in (-1, MAX_PAINT_DEPTH+1, True, 1., None):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                paint_slack(depth)
        for confirmed, provenance in ((False, 'test'), (True, ''), (True, None)):
            with self.assertRaises(ValueError):
                PaintedCleanDisplayFamily(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32),
                    True, 'clean', 2, confirmed, provenance)

    def test_source_code_depth_bound_without_artwork_execution(self):
        with patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no fixture')):
            bounds = source_depth_bounds()
        self.assertEqual(set(bounds), {'_artwork', '_platform_art', '_desk_art', '_coast_art', '_forest_art', '_courtyard_art'})
        self.assertLessEqual(max(bounds.values()), 128)
        # F<=254 is a separate code-applicability premise, not a solver prior.
        self.assertLess(Fraction(254)+128*PAINT_STEP_ERROR, 255)

    def test_target_palettes_are_code_bounded_for_applicability_only(self):
        with patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no fixture')):
            maximums = source_palette_bounds()
        self.assertEqual(maximums, dict(_artwork=248, _platform_art=229, _desk_art=226,
            _coast_art=224, _forest_art=239, _courtyard_art=224))

    def test_declared_opacity_and_uint8_mask_conversion_match_recurrence_coverage(self):
        opacities = {1.}
        for filename in ('eval/multiscene_fixture.py', 'eval/regression_fixture.py'):
            for node in ast.walk(ast.parse((ROOT/filename).read_text())):
                if isinstance(node, ast.Call):
                    for value in node.keywords:
                        if value.arg == 'opacity':
                            opacities.add(ast.literal_eval(value.value))
        mask = np.arange(256, dtype=np.uint8)
        for opacity in opacities:
            self.assertGreaterEqual(opacity, 0)
            self.assertLessEqual(opacity, 1)
            coverage = mask.astype(np.float32)*(float(opacity)/255.)
            self.assertEqual(coverage.dtype, np.float32)
            self.assertTrue(np.all((coverage >= 0) & (coverage <= 1)))
        entry_coverage = mask.astype(np.float32)/255
        self.assertEqual(entry_coverage.dtype, np.float32)
        self.assertTrue(np.all((entry_coverage >= 0) & (entry_coverage <= 1)))

    def test_endpoints_tiny_alpha_and_beta_one_keep_their_native_models(self):
        coverages = np.array([0, np.nextafter(np.float32(0), np.float32(1)), 2**-30, 2**-25, 1], np.float32)
        p, alpha = paint(np.zeros((5, 3), np.float32), np.zeros(5, np.float32), coverages,
            np.full((5, 3), 255, np.float32))
        self.assertGreater(p[2, 0], 0)
        self.assertEqual(np.float32(1)-alpha[2], 1)
        for color, a in zip(p, alpha):
            backgrounds = np.array([[0, 0, 0], [25, 125, 255]], np.float32)
            images = np.array([native(color, a, b) for b in backgrounds])
            fitted = family(backgrounds, images, 1)
            self.assertTrue(contains(fitted.polytope, [*color, np.float32(1)-a]))
            query = np.array([91, 0, 255], np.float32)
            result = fitted.query(query)
            self.assertTrue(result['continuous_outer_nonempty_verified'])
            self.assertTrue(np.all(native(color, a, query) >= result['lower']))
            self.assertTrue(np.all(native(color, a, query) <= result['upper']))

    def test_general_paint_can_exceed255_and_clipped_zero_background_is_one_sided(self):
        a = np.float32(7.123803516151384e-05)
        p, alpha = paint(np.full((1, 3), 255, np.float32), np.ones(1, np.float32),
            np.array([a]), np.full((1, 3), 255, np.float32))
        self.assertTrue(np.all(p[0] > 255))
        self.assertEqual(alpha[0], 1)
        fitted = family([[0, 0, 0]], [[255, 255, 255]], 2)
        self.assertTrue(contains(fitted.polytope, [*p[0], 0]))
        self.assertTrue(np.all(fitted.polytope.upper[:3] > 255))
        result = fitted.query(np.zeros(3, np.float32))
        self.assertTrue(result['display_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [255, 255, 255])

    def test_exact_witness_uses_widened_box_and_refuses_subnormal_contradiction(self):
        lo = float(np.nextafter(np.float32(255), np.float32(np.inf)))
        rows = np.array([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]], np.float64)
        polytope = BoundedPolytope(rows, np.full(3, -lo), np.zeros(4), np.array([256, 256, 256, 1.]))
        witness = outer_witness(polytope)
        self.assertIsNotNone(witness)
        self.assertTrue(all(value > 255 for value in witness[:3]))
        tiny = np.nextafter(np.float32(0), np.float32(1))
        fitted = family(np.zeros((2, 3), np.float32), np.array([[0, 0, 0], [tiny, tiny, tiny]], np.float32), 128)
        with patch('probes.contrast_linear_bounds.linprog', side_effect=AssertionError('empty before LP')):
            result = fitted.query(np.zeros(3, np.float32))
        self.assertFalse(result['continuous_outer_nonempty_verified'])
        self.assertEqual(result['family_bounds']['status'], 'empty_outer_family')

    def test_coupling_excludes_old_nonphysical_models_without_identifying_coefficients(self):
        old = CleanDisplayFamily(np.zeros((1, 3), np.float32), np.full((1, 3), 100, np.float32), True, 'test')
        new = family([[0, 0, 0]], [[100, 100, 100]], 128)
        self.assertTrue(contains(old.polytope, [100, 100, 100, 1]))
        self.assertFalse(contains(new.polytope, [100, 100, 100, 1]))
        self.assertTrue(contains(new.polytope, [100, 100, 100, 0]))
        query = np.full(3, 100, np.float32)
        previous, result = old.query(query), new.query(query)
        self.assertTrue(np.all(result['upper'] < previous['upper']-30))
        self.assertFalse(result['display_singleton'])
        self.assertFalse(result['stored_native_feasibility_verified'])
        self.assertFalse(result['native_candidate'])
        self.assertFalse(result['palette_prior_assumed'])

    def test_bounded_random_recurrence_and_rounding_containment(self):
        rng = np.random.default_rng(1764)
        p, alpha = np.zeros((48, 3), np.float32), np.zeros(48, np.float32)
        checkpoints = (1, 2, 7, 64, 128, MAX_PAINT_DEPTH)
        for step in range(1, MAX_PAINT_DEPTH+1):
            bits = rng.integers(0, 0x3f800001, 48, dtype=np.uint32)
            coverage = bits.view(np.float32)
            foreground = rng.uniform(0, 255, (48, 3)).astype(np.float32)
            if step % 3 == 0:
                foreground[:] = 255
            p, alpha = paint(p, alpha, coverage, foreground)
            self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))
            self.assertTrue(np.isfinite(p).all())
            self.assertTrue(np.all(p < 256))
            if step in checkpoints:
                slack = float(paint_slack(step))
                self.assertTrue(np.all(p.astype(np.float64)-255*alpha[:, None].astype(np.float64) <= slack))
                beta = np.float32(1)-alpha
                self.assertTrue(np.all(p.astype(np.float64)+255*beta[:, None].astype(np.float64)
                    <= 255+slack+255*float(BETA_ERROR)))
                for index in range(3):
                    backgrounds = rng.uniform(0, 255, (3, 3)).astype(np.float32)
                    backgrounds[0] = 0
                    images = np.array([native(p[index], alpha[index], b) for b in backgrounds])
                    fitted = family(backgrounds, images, step)
                    self.assertTrue(contains(fitted.polytope, [*p[index], beta[index]]))
                    query = rng.uniform(0, 255, 3).astype(np.float32)
                    result = fitted.query(query)
                    self.assertTrue(result['continuous_outer_nonempty_verified'])
                    self.assertTrue(np.all(native(p[index], alpha[index], query) >= result['lower']))
                    self.assertTrue(np.all(native(p[index], alpha[index], query) <= result['upper']))

    def test_immutable_source_arrays_and_solver_failure_do_not_create_certificates(self):
        backgrounds = np.zeros((1, 3), np.float32)
        image = np.full((1, 3), 123, np.float32)
        fitted = family(backgrounds, image, 128)
        backgrounds[:] = 250; image[:] = 1
        np.testing.assert_array_equal(fitted.image, [[123, 123, 123]])
        with self.assertRaises(ValueError):
            fitted.image.setflags(write=True)
        with patch('probes.contrast_linear_bounds.linprog', side_effect=RuntimeError('synthetic solver failure')):
            result = fitted.query(np.zeros(3, np.float32))
        self.assertEqual(result['family_bounds']['status'], 'solver_failure')
        self.assertFalse(result['display_singleton'])
        self.assertIsNone(result['lower'])


if __name__ == '__main__':
    unittest.main()
