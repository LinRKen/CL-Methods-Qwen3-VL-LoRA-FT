"""Independent CPU plotting checks: importing this script must not import torch."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('gradient_renderer', REPO / 'scripts/visualization/render_gradients.py')
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.record)
    before = {str(p.relative_to(root)): renderer.sha256(p) for p in root.rglob('*') if p.is_file()}
    assert 'torch' not in sys.modules
    output = renderer.render_record(root, output_root=args.output, render_id='first', dpi=100)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert len(manifest['plots']) == 4
    for plot in manifest['plots']:
        assert plot['vmin'] == -plot['vmax']
        assert plot['vmax'] == (plot['actual_max_abs'] or 1)
        assert renderer.sha256(output / plot['file']) == plot['sha256']
        assert (output / plot['file']).stat().st_size > 1000
    assert {p['statuses']['before'] for p in manifest['plots']} == {'present', 'missing', 'zero'}
    second = renderer.render_record(root, output_root=args.output, render_id='second', dpi=100)
    assert second != output and (second / 'manifest.json').exists()
    errors = []
    for options in ({'render_id': 'first'}, {'render_id': '../unsafe'},
                    {'name_contains': 'does-not-exist'}, {'dpi': 49},
                    {'output_root': str(root / 'overlap')}):
        effective = {'output_root': args.output, **options}
        try:
            renderer.render_record(root, **effective)
        except (ValueError, FileExistsError) as error:
            errors.append(type(error).__name__)
        else:
            raise AssertionError('Expected render rejection: %s' % options)
    assert before == {str(p.relative_to(root)): renderer.sha256(p) for p in root.rglob('*') if p.is_file()}
    assert 'torch' not in sys.modules
    report = {'torch_imported': False, 'source_unchanged': True,
        'renders': [str(output), str(second)], 'plots_per_render': 4,
        'shared_symmetric_scale': True, 'expected_rejections': errors}
    renderer.write_json(Path(args.output) / 'verification.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
