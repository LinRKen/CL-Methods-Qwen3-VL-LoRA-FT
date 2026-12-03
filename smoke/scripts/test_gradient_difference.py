"""CPU checks for raw after-minus-before rendering and catalog binding."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import unittest
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts/visualization'))
from gradient_scales import MODES, gradient_difference, display_mapping, gradient_statistics
from render_gradients import render_record
spec = importlib.util.spec_from_file_location('gallery', REPO/'scripts/visualization/web/server.py')
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)
RECORD = OUTPUT = None

class DifferenceTests(unittest.TestCase):
    def test_subtract_raw_before_normalizing(self):
        before = np.array([[1., -2.], [3., 4.]], dtype=np.float32)
        after = before * 2
        delta = gradient_difference(before, after)
        np.testing.assert_array_equal(delta, before)
        for mode in MODES:
            shown, norm, meta = display_mapping({'difference': delta}, mode)
            self.assertEqual(meta['actual_max_abs'], 4.)
            self.assertEqual(float(norm(0)), .5)
            if mode == 'independent-linear':
                np.testing.assert_array_equal(shown['difference'], before / 4)
                self.assertEqual(meta['divisors'], {'difference': 4.})
            else:
                np.testing.assert_array_equal(shown['difference'], delta)
        np.testing.assert_array_equal(after, before * 2)
        self.assertFalse(np.shares_memory(delta, before))
        self.assertFalse(np.shares_memory(delta, after))

    def test_sign_zero_and_missing(self):
        before = np.array([[1., -1., 0.]], dtype=np.float32)
        after = np.array([[-1., 1., 0.]], dtype=np.float32)
        np.testing.assert_array_equal(gradient_difference(before, after), [[-2., 2., 0.]])
        delta = gradient_difference(before, before)
        self.assertEqual(gradient_statistics(delta)['zero_count'], 3)
        for mode in MODES:
            shown, norm, _ = display_mapping({'difference': delta}, mode)
            np.testing.assert_allclose(norm(shown['difference']), .5)
        for a, b in ((None, before), (before, None), (None, None)):
            self.assertIsNone(gradient_difference(a, b))

    def test_mismatched_and_nonfinite_rejected(self):
        for a, b in ((np.ones((2, 1)), np.ones((1, 2))),
                     (np.ones(2), np.ones(2)),
                     (np.ones((1, 1)), np.array([[np.nan]]))):
            with self.assertRaises(ValueError):
                gradient_difference(a, b)

class DifferenceRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwenvl.train.gradient_io import sha256
        cls.hashes = {str(p):sha256(p) for p in Path(RECORD).rglob('*') if p.is_file()}
        cls.comparison = render_record(RECORD, output_root=OUTPUT/'comparison', render_id='render', normalizations=MODES, dpi=80)
        cls.difference = render_record(RECORD, output_root=OUTPUT/'difference', render_id='render', normalizations=MODES, dpi=80, view='difference')
        cls.base_run = OUTPUT/'catalog-comparison'/'experiment'/'run'
        cls.delta_run = OUTPUT/'catalog-difference'/'experiment'/'run'
        shutil.copytree(cls.comparison, cls.base_run/'tune-motion'/'render')
        shutil.copytree(cls.difference, cls.delta_run/'tune-motion'/'render')
        cls.difference = cls.delta_run/'tune-motion'/'render'
        cls.manifest = json.loads((cls.difference/'manifest.json').read_text())

    def test_render_statistics_match_raw_tensors(self):
        from safetensors import safe_open
        from qwenvl.train.gradient_record import validate_record
        from qwenvl.train.gradient_io import sha256
        _, _, entries, paths = validate_record(RECORD)
        self.assertEqual(self.manifest['status'], 'complete')
        with safe_open(str(paths['before']), framework='np') as before, safe_open(str(paths['after']), framework='np') as after:
            for plot in self.manifest['plots']:
                name = plot['parameter']
                a = before.get_tensor(name) if entries['before'][name]['status'] != 'missing' else None
                b = after.get_tensor(name) if entries['after'][name]['status'] != 'missing' else None
                delta = gradient_difference(a, b)
                self.assertEqual(plot['statistics']['difference'], gradient_statistics(delta))
                self.assertEqual(set(plot['variants']), set(MODES))
                for variant in plot['variants'].values():
                    self.assertEqual(sha256(self.difference/variant['file']), variant['sha256'])
                    self.assertTrue((self.difference/variant['file']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))

    def test_catalog_has_six_combinations(self):
        catalog, images, manifests = gallery.load_catalog(self.base_run, self.delta_run)
        self.assertEqual([v['id'] for v in catalog['views']], ['comparison', 'difference'])
        self.assertEqual(catalog['image_count'], catalog['plot_count'] * 6)
        self.assertEqual(len(catalog['normalizations']), 3)
        for plot in catalog['plots']:
            for group in ('variants', 'differences'):
                for variant in plot[group].values():
                    self.assertIn(variant['url'], images)
            self.assertIn('difference', plot['statistics'])
        self.assertIn('difference/motion', manifests)

    def test_old_comparison_catalog_is_unchanged(self):
        catalog, _, _ = gallery.load_catalog(self.base_run)
        self.assertEqual([v['id'] for v in catalog['views']], ['comparison'])
        self.assertEqual(catalog['image_count'], catalog['plot_count'] * 3)
        self.assertTrue(all('differences' not in p for p in catalog['plots']))

    def test_wrong_source_and_shape_are_rejected(self):
        original = (self.difference/'manifest.json').read_text()
        for mutate in (
            lambda m: m['configuration'].update(source_manifest_sha256='wrong'),
            lambda m: m['plots'][0].update(shape=[999,999]),
            lambda m: m['plots'].pop(),
            lambda m: m['configuration'].update(view='comparison'),
            lambda m: m['plots'][0]['variants']['shared-linear'].update(file='../escape.png'),
        ):
            data = json.loads(original)
            mutate(data)
            try:
                (self.difference/'manifest.json').write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    gallery.load_catalog(self.base_run, self.delta_run)
            finally:
                (self.difference/'manifest.json').write_text(original)

    def test_sources_unchanged_without_torch(self):
        from qwenvl.train.gradient_io import sha256
        self.assertEqual(self.hashes, {str(p):sha256(p) for p in Path(RECORD).rglob('*') if p.is_file()})
        self.assertNotIn('torch', sys.modules)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args, rest = parser.parse_known_args()
    RECORD, OUTPUT = args.record, args.output
    OUTPUT.mkdir(parents=True, exist_ok=False)
    result = unittest.main(argv=[sys.argv[0]]+rest, exit=False).result
    report = {'tests':result.testsRun, 'failures':len(result.failures), 'errors':len(result.errors), 'torch_imported':'torch' in sys.modules}
    (OUTPUT/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    raise SystemExit(0 if result.wasSuccessful() else 1)
