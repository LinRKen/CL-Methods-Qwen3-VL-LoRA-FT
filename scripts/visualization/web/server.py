#!/usr/bin/env python3
"""Read-only gallery for manifest-backed LoRA gradient heatmaps (stdlib only)."""
import argparse
import datetime
import hashlib
import json
import mimetypes
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

TASK_ORDER = ['motion', 'hypo', 'pattern', 'nav', 'view', 'geo']
MODULE_ORDER = {'q_proj': 0, 'k_proj': 1, 'v_proj': 2, 'o_proj': 3}
NORMALIZATIONS = [
    {'id': 'shared-symlog', 'label': '共用对称对数色标',
     'difference_description': '对原始梯度逐元素计算 ΔG = after − before，再应用对称对数色标；保留符号与零点，色条为原始差值。',
     'description': '默认：前后共用非线性色标，保留正负号与零点，增强小梯度细节。色条仍为原始梯度数值。'},
    {'id': 'independent-linear', 'label': '各自归一化 · 看结构',
     'difference_description': '先计算原始差值 ΔG = after − before，再除以该差值的最大绝对值，映射到 [-1, 1]。仅看差值结构，颜色不能比较绝对变化大小。',
     'description': 'before、after 分别除以自身最大绝对值，映射到 [-1, 1]。仅比较结构，颜色深浅不能比较绝对梯度大小。'},
    {'id': 'shared-linear', 'label': '共用线性色标 · 看量级',
     'difference_description': '原始差值 ΔG = after − before 使用以零为中心的对称线性色标。正负表示梯度值增减，不代表绝对值增减。',
     'description': '前后共用原始梯度线性色标，便于比较绝对大小；少数大值可能使小梯度接近白色。'},
]
STATIC_ROOT = Path(__file__).resolve().parent
STATIC_FILES = {'/': 'index.html', '/index.html': 'index.html', '/style.css': 'style.css', '/app.js': 'app.js'}


def load_static_assets(root):
    # Freeze one matching HTML/JS/CSS bundle for this server process. Content hashes
    # change the URLs when assets change, including behind a CDN caching /app.js.
    assets = {}
    html = (root / 'index.html').read_text(encoding='utf-8')
    for route, name in STATIC_FILES.items():
        if name == 'index.html':
            continue
        body = (root / name).read_bytes()
        content_type = mimetypes.guess_type(name)[0] or 'application/octet-stream'
        if content_type.startswith('text/') or content_type == 'application/javascript':
            content_type += '; charset=utf-8'
        assets[route] = (body, content_type)
        version = hashlib.sha256(body).hexdigest()
        html = html.replace('"' + route + '"', '"' + route + '?v=' + version + '"')
    page = (html.encode('utf-8'), 'text/html; charset=utf-8')
    assets['/'] = assets['/index.html'] = page
    return assets


def load_catalog(root, difference_root=None, *, view="comparison"):
    tasks, plots, images, manifests = [], [], {}, {}
    supported = {item['id'] for item in NORMALIZATIONS}
    folders = sorted(root.glob('tune-*'), key=lambda p: (TASK_ORDER.index(p.name[5:]) if p.name[5:] in TASK_ORDER else 99, p.name))
    for folder in folders:
        candidates = sorted(folder.glob('*/manifest.json'))
        if len(candidates) != 1:
            raise ValueError('Expected one render manifest in {}; got {}'.format(folder, len(candidates)))
        path = candidates[0]
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('status') != 'complete':
            raise ValueError('Render is not complete: {}'.format(path))
        if manifest.get('configuration', {}).get('view', 'comparison') != view:
            raise ValueError('Unexpected gradient view: ' + str(path))
        task = folder.name[5:]
        manifests[task] = path
        count, parameters = 0, set()
        for entry in manifest.get('plots', []):
            parameter = entry['parameter']
            if parameter in parameters:
                raise ValueError('Duplicate parameter: ' + parameter)
            parameters.add(parameter)
            raw_variants = entry.get('variants') or {'shared-linear': {
                'file': entry['file'], 'vmin': entry.get('vmin'), 'vmax': entry.get('vmax'),
                'actual_max_abs': entry.get('actual_max_abs'), 'shared': True}}
            variants = {}
            for mode, variant in raw_variants.items():
                if mode not in supported:
                    raise ValueError('Unsupported normalization in manifest: ' + mode)
                filename = variant['file']
                if Path(filename).name != filename or not filename.endswith('.png'):
                    raise ValueError('Invalid image filename in manifest: {}'.format(filename))
                image = (path.parent / filename).resolve(strict=True)
                if path.parent.resolve() not in image.parents:
                    raise ValueError('Image escapes render directory: ' + filename)
                if not image.is_file() or image.stat().st_size == 0:
                    raise ValueError('Missing/empty image: {}'.format(image))
                prefix = '/images/difference' if view == 'difference' else '/images'
                key = '{}/{}/{}/{}'.format(prefix, task, mode, filename)
                if key in images:
                    raise ValueError('Duplicate image route: ' + key)
                images[key] = image
                variants[mode] = dict(variant, url='{}/{}/{}/{}'.format(
                    prefix, quote(task, safe=''), quote(mode, safe=''), quote(filename, safe='')))
            primary_mode = next(item['id'] for item in NORMALIZATIONS if item['id'] in variants)
            primary = variants[primary_mode]
            # Preserve old links to the top-level image, including legacy manifests.
            legacy = ('/images/difference' if view == 'difference' else '/images') + '/{}/{}'.format(task, entry['file'])
            listed_file = next((images[v['url']] for v in variants.values() if v['file'] == entry['file']), None)
            if listed_file is None:
                raise ValueError('Primary image is absent from variants')
            images[legacy] = listed_file
            layer_match = re.search(r'language_model\.layers\.(\d+)\.', parameter)
            module_match = re.search(r'self_attn\.([^.]+)\.', parameter)
            factor_match = re.search(r'\.lora_([AB])\.', parameter)
            plots.append({
                'id': task + ':' + parameter, 'task': task, 'parameter': parameter,
                'layer': int(layer_match.group(1)) if layer_match else None,
                'module': module_match.group(1) if module_match else 'other',
                'factor': factor_match.group(1) if factor_match else '?',
                'shape': entry.get('shape', []), 'vmin': primary.get('vmin'),
                'vmax': primary.get('vmax'), 'actual_max_abs': entry.get('actual_max_abs'),
                'statuses': entry.get('statuses', {}), 'statistics': entry.get('statistics', {}),
                'filename': primary['file'], 'url': primary['url'], 'variants': variants,
            })
            count += 1
        tasks.append({'id': task, 'label': task.capitalize(), 'count': count, 'manifest_url': '/api/manifests/' + quote(task, safe='')})
    if not plots:
        raise ValueError('No plots found in {}'.format(root))
    views = [{'id': 'comparison', 'label': 'before / after 分开展示'}]
    if difference_root is not None:
        if view != 'comparison':
            raise ValueError('Difference supplements require a comparison catalog')
        other, extra_images, extra_manifests = load_catalog(difference_root, view='difference')
        if (other['experiment'], other['run']) != (root.parent.name, root.name):
            raise ValueError('Difference experiment/run does not match comparison')
        if set(extra_manifests) != set(manifests):
            raise ValueError('Difference tasks do not match comparison')
        for task, path in manifests.items():
            before = json.loads(path.read_text())['configuration'].get('source_manifest_sha256')
            after = json.loads(extra_manifests[task].read_text())['configuration'].get('source_manifest_sha256')
            if not before or before != after:
                raise ValueError('Difference gradient source does not match: ' + task)
        extra_plots = {plot['id']: plot for plot in other['plots']}
        if set(extra_plots) != {plot['id'] for plot in plots}:
            raise ValueError('Difference parameters do not match comparison')
        for plot in plots:
            difference = extra_plots[plot['id']]
            if difference['shape'] != plot['shape'] or difference['statuses'] != plot['statuses']:
                raise ValueError('Difference shape/status mismatch: ' + plot['id'])
            plot['differences'] = difference['variants']
            plot['statistics']['difference'] = difference['statistics'].get('difference')
        images.update(extra_images)
        manifests.update({'difference/' + task: path for task, path in extra_manifests.items()})
        views.append({'id': 'difference', 'label': '梯度差值 after − before'})
    common_modes = set.intersection(*(set(plot['variants']) for plot in plots))
    if difference_root is not None:
        common_modes &= set.intersection(*(set(plot['differences']) for plot in plots))
    available = [item for item in NORMALIZATIONS if item['id'] in common_modes]
    if not available:
        raise ValueError('Plots have no common normalization mode')
    rank = {task['id']: i for i, task in enumerate(tasks)}
    plots.sort(key=lambda p: (rank[p['task']], p['layer'] if p['layer'] is not None else 999, MODULE_ORDER.get(p['module'], 99), p['factor'], p['filename']))
    catalog = {
        'title': 'LoRA 梯度对照', 'experiment': root.parent.name, 'run': root.name,
        'root': str(root), 'loaded_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'tasks': tasks, 'layers': sorted(set(p['layer'] for p in plots if p['layer'] is not None)),
        'modules': sorted(set(p['module'] for p in plots), key=lambda x: (MODULE_ORDER.get(x, 99), x)),
        'plot_count': len(plots),
        'image_count': sum(len(p['variants']) + len(p.get('differences', {})) for p in plots),
        'matrix_count': sum(sum(s in ('present', 'zero') for s in p['statuses'].values()) for p in plots),
        'views': views, 'default_view': 'comparison',
        'difference_root': str(difference_root) if difference_root is not None else None,
        'normalizations': available, 'default_normalization': available[0]['id'], 'plots': plots,
    }
    return catalog, images, manifests


class GalleryServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, catalog, images, manifests):
        self.static_assets = load_static_assets(STATIC_ROOT)
        self.catalog = catalog
        self.catalog_bytes = json.dumps(catalog, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        self.images = images
        self.manifests = manifests
        super().__init__(address, GalleryHandler)


class GalleryHandler(BaseHTTPRequestHandler):
    server_version = 'LoRAGallery/1.3'

    def do_GET(self):
        self.dispatch(False)

    def do_HEAD(self):
        self.dispatch(True)

    def send_headers(self, length, content_type, cache='no-cache', status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', cache)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()

    def data(self, body, content_type, head, status=200, cache="no-cache"):
        self.send_headers(len(body), content_type, cache=cache, status=status)
        if not head:
            self.wfile.write(body)

    def file(self, path, head, image=False):
        content_type = mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
        if content_type.startswith('text/') or content_type == 'application/javascript':
            content_type += '; charset=utf-8'
        self.send_headers(path.stat().st_size, content_type, 'public, max-age=86400' if image else 'no-cache')
        if not head:
            with path.open('rb') as stream:
                shutil.copyfileobj(stream, self.wfile)

    def dispatch(self, head):
        try:
            route = unquote(urlsplit(self.path).path)
            if route == '/api/catalog':
                return self.data(self.server.catalog_bytes, 'application/json; charset=utf-8', head)
            if route == '/api/health':
                body = json.dumps({'status': 'ok', 'tasks': len(self.server.catalog['tasks']),
                                   'plots': self.server.catalog['plot_count'],
                                   'images': self.server.catalog['image_count'],
                                   'views': [item['id'] for item in self.server.catalog['views']],
                                   'normalizations': [item['id'] for item in self.server.catalog['normalizations']]}).encode()
                return self.data(body, 'application/json; charset=utf-8', head)
            if route.startswith('/api/manifests/'):
                task = route[len('/api/manifests/'):]
                if task in self.server.manifests:
                    return self.file(self.server.manifests[task], head)
            if route in self.server.static_assets:
                body, content_type = self.server.static_assets[route]
                return self.data(body, content_type, head, cache="no-store")
            if route in self.server.images:
                return self.file(self.server.images[route], head, image=True)
            return self.data(b'{"error":"not found"}', 'application/json; charset=utf-8', head, status=404)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heatmap-run-dir', required=True, type=Path, help='heatmaps/<experiment>/<tune-run>')
    parser.add_argument('--difference-run-dir', type=Path, help='Optional matching difference renders')
    parser.add_argument('--host', default='127.0.0.1', choices=['127.0.0.1', 'localhost'])
    parser.add_argument('--port', default=18766, type=int)
    args = parser.parse_args()
    root = args.heatmap_run_dir.resolve(strict=True)
    difference_root = args.difference_run_dir.resolve(strict=True) if args.difference_run_dir else None
    catalog, images, manifests = load_catalog(root, difference_root)
    server = GalleryServer((args.host, args.port), catalog, images, manifests)
    print(json.dumps({'status': 'listening', 'host': args.host, 'port': args.port,
                      'tasks': len(catalog['tasks']), 'plots': len(catalog['plots']),
                      'images': catalog['image_count'], 'root': str(root)}, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
