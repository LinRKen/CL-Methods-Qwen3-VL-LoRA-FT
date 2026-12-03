"""CPU checks for gradient color mappings, raw statistics and gallery compatibility."""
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
from gradient_scales import MODES, display_mapping, gradient_statistics
from render_gradients import render_record

spec = importlib.util.spec_from_file_location('gradient_gallery', REPO / 'scripts/visualization/web/server.py')
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)
RECORD = OUTPUT = None


class GradientScaleTests(unittest.TestCase):
    def setUp(self):
        self.before = np.array([[-10., -.001, 0.], [.001, 2., 10.]], dtype=np.float32)
        self.after = self.before * np.float32(.001)
        self.arrays = {'before': self.before, 'after': self.after}

    def test_raw_statistics(self):
        stats = gradient_statistics(np.array([[-4., -1.], [0., 3.]], dtype=np.float32))
        self.assertEqual(stats['max_abs'], 4.)
        self.assertEqual(stats['zero_count'], 1)
        self.assertEqual(stats['count'], 4)
        self.assertAlmostEqual(stats['rms'], np.sqrt(6.5))
        self.assertEqual(stats['mean'], -.5)
        self.assertEqual(stats['abs_p50'], 2.)

    def test_shared_linear_uses_both_panels(self):
        shown, norm, meta = display_mapping({'before': self.after, 'after': self.before}, 'shared-linear')
        self.assertEqual(meta['vmax'], 10.)
        np.testing.assert_allclose(norm(np.array([-10., 0., 10.])), [0., .5, 1.])
        self.assertIs(shown['after'], self.before)

    def test_symlog_preserves_sign_zero_and_order(self):
        _, norm, meta = display_mapping(self.arrays, 'shared-symlog')
        x = np.array([-.1, -.001, 0., .001, .1])
        self.assertTrue(np.all(np.diff(norm(x)) > 0))
        np.testing.assert_allclose(norm(x) + norm(-x), 1.)
        self.assertEqual(float(norm(0.)), .5)
        self.assertAlmostEqual(meta['linthresh'], .001)
        self.assertIn(0., meta['ticks'])
        self.assertTrue(all(abs(tick) >= meta['linthresh'] for tick in meta['ticks'] if tick))
        self.assertLessEqual(len(meta['ticks']), 11)

    def test_symlog_exposes_small_values_without_clipping(self):
        _, log, _ = display_mapping(self.arrays, 'shared-symlog')
        _, linear, _ = display_mapping(self.arrays, 'shared-linear')
        self.assertGreater(float(log(.001) - .5), float(linear(.001) - .5) * 100)
        np.testing.assert_allclose(log(np.array([-10., 10.])), [0., 1.])

    def test_independent_normalization_is_structure_only(self):
        shown, norm, meta = display_mapping(self.arrays, 'independent-linear')
        np.testing.assert_allclose(shown['before'], shown['after'], atol=1e-7)
        self.assertFalse(meta['shared'])
        self.assertAlmostEqual(meta['divisors']['before'] / meta['divisors']['after'], 1000., places=3)
        np.testing.assert_allclose(norm(np.array([-1., 0., 1.])), [0., .5, 1.])

    def test_source_arrays_never_change(self):
        originals = {key: value.copy() for key, value in self.arrays.items()}
        for mode in MODES:
            display_mapping(self.arrays, mode)
            gradient_statistics(self.before)
        for key in self.arrays:
            np.testing.assert_array_equal(self.arrays[key], originals[key])

    def test_all_zero_and_missing_remain_distinct(self):
        arrays = {'before': np.zeros((2, 3), dtype=np.float32), 'after': None}
        for mode in MODES:
            shown, norm, meta = display_mapping(arrays, mode)
            self.assertIsNone(shown['after'])
            self.assertTrue(np.isfinite(norm(shown['before'])).all())
            np.testing.assert_allclose(norm(shown['before']), .5)
        self.assertIsNone(gradient_statistics(None))
        self.assertEqual(gradient_statistics(arrays['before'])['zero_count'], 6)

    def test_invalid_mapping_arguments_fail(self):
        for ratio in (0., -1., float('nan'), float('inf'), 2.):
            with self.assertRaises(ValueError):
                display_mapping(self.arrays, 'shared-symlog', ratio)
        with self.assertRaises(ValueError):
            display_mapping(self.arrays, 'unknown')
        for modes in ([], ['shared-linear', 'shared-linear'], ['unknown']):
            with self.assertRaises(ValueError):
                render_record(RECORD, output_root=OUTPUT, normalizations=modes)

    def test_invalid_statistics_fail(self):
        for array in (np.array([[float('nan')]]), np.array([[float('inf')]]), np.ones(3)):
            with self.assertRaises(ValueError):
                gradient_statistics(array)


class RenderAndGalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwenvl.train.gradient_io import sha256
        cls.hashes = {str(p): sha256(p) for p in Path(RECORD).rglob('*') if p.is_file()}
        cls.multi = render_record(RECORD, output_root=OUTPUT, render_id='multiscale', normalizations=MODES, dpi=80)
        cls.legacy = render_record(RECORD, output_root=OUTPUT, render_id='linear', dpi=80)
        cls.manifest = json.loads((cls.multi / 'manifest.json').read_text())

    def test_complete_multiscale_pngs_and_raw_statistics(self):
        from qwenvl.train.gradient_io import sha256
        self.assertEqual(self.manifest['status'], 'complete')
        self.assertEqual(len(self.manifest['plots']), 4)
        self.assertEqual({p['statuses']['before'] for p in self.manifest['plots']}, {'present','zero','missing'})
        for plot in self.manifest['plots']:
            self.assertEqual(set(plot['variants']), set(MODES))
            for mode, v in plot['variants'].items():
                path = self.multi / v['file']
                self.assertEqual(path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
                self.assertEqual(sha256(path), v['sha256'])
                self.assertGreater(path.stat().st_size, 1000)
            for stage in ('before', 'after'):
                self.assertEqual(plot['statistics'][stage] is None, plot['statuses'][stage] == 'missing')

    def make_catalog(self, render, name, legacy=False):
        root = Path(OUTPUT) / name
        target = root / 'tune-motion' / 'render'
        shutil.copytree(render, target)
        if legacy:
            p = target / 'manifest.json'
            data = json.loads(p.read_text())
            for plot in data['plots']:
                plot.pop('variants', None)
                plot.pop('statistics', None)
            p.write_text(json.dumps(data))
        return root, gallery.load_catalog(root)

    def test_gallery_all_modes_and_exact_image_routes(self):
        root, (catalog, images, manifests) = self.make_catalog(self.multi, 'multi-catalog')
        self.assertEqual(catalog['default_normalization'], 'shared-symlog')
        self.assertEqual(catalog['plot_count'], 4)
        self.assertEqual(catalog['image_count'], 12)
        for plot in catalog['plots']:
            for variant in plot['variants'].values():
                self.assertIn(variant['url'], images)
        self.assertNotIn('/images/motion/../../manifest.json', images)

    def test_legacy_catalog_remains_supported(self):
        _, (catalog, images, manifests) = self.make_catalog(self.legacy, 'legacy-catalog', legacy=True)
        self.assertEqual(catalog['default_normalization'], 'shared-linear')
        self.assertEqual([v['id'] for v in catalog['normalizations']], ['shared-linear'])
        for plot in catalog['plots']:
            self.assertIn('/images/motion/' + plot['filename'], images)

    def test_ambiguous_and_escaping_images_rejected(self):
        root, _ = self.make_catalog(self.multi, 'ambiguous-catalog')
        shutil.copytree(root/'tune-motion/render', root/'tune-motion/second')
        with self.assertRaises(ValueError):
            gallery.load_catalog(root)
        root, _ = self.make_catalog(self.multi, 'unsafe-catalog')
        path = root/'tune-motion/render/manifest.json'
        data = json.loads(path.read_text())
        data['plots'][0]['variants']['shared-symlog']['file'] = '../escape.png'
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            gallery.load_catalog(root)

    def test_gradient_files_unchanged_and_torch_not_imported(self):
        from qwenvl.train.gradient_io import sha256
        self.assertEqual(self.hashes, {str(p): sha256(p) for p in Path(RECORD).rglob('*') if p.is_file()})
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', required=True)
    parser.add_argument('--output', required=True)
    args, rest = parser.parse_known_args()
    RECORD, OUTPUT = args.record, args.output
    Path(OUTPUT).mkdir(parents=True, exist_ok=False)
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    report = {'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors), 'torch_imported': 'torch' in sys.modules}
    (Path(OUTPUT)/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    raise SystemExit(0 if result.wasSuccessful() else 1)
