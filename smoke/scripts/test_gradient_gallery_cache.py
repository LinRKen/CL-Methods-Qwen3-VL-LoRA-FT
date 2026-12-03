"""CPU HTTP regression for matching HTML/script/style releases behind a CDN."""
import hashlib
import importlib.util
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('gallery', REPO / 'scripts/visualization/web/server.py')
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'index.html').write_bytes((gallery.STATIC_ROOT / 'index.html').read_bytes())
        (self.root / 'app.js').write_bytes(b'console.log("old script");')
        (self.root / 'style.css').write_bytes(b'body { color: black; }')
        (self.root / 'image.png').write_bytes(b'\x89PNG\r\n\x1a\nfixture')
        self.catalog = {'tasks': [], 'plots': [], 'image_count': 1,
                        'views': [{'id': 'comparison'}], 'normalizations': []}
        self.servers = []
        self.silence = mock.patch.object(gallery.GalleryHandler, 'log_message', lambda *args: None)
        self.silence.start()
        self.addCleanup(self.silence.stop)
        self.addCleanup(self.close_servers)

    def close_servers(self):
        for server, thread in self.servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())

    def start(self):
        with mock.patch.object(gallery, 'STATIC_ROOT', self.root):
            server = gallery.GalleryServer(('127.0.0.1', 0), self.catalog,
                                          {'/images/fixture.png': self.root / 'image.png'}, {})
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append((server, thread))
        return 'http://127.0.0.1:' + str(server.server_port)

    def get(self, base, route='/', method='GET'):
        with urlopen(Request(base + route, method=method), timeout=5) as response:
            return response.read(), response.headers

    def urls(self, body):
        return dict((name, re.search('(?:src|href)="(' + re.escape('/' + name) + r'\?v=[a-f0-9]{64})"',
                                    body.decode('utf-8')).group(1))
                    for name in ('app.js', 'style.css'))

    def test_versions_match_content_and_change_independently(self):
        first = gallery.load_static_assets(self.root)
        urls = self.urls(first['/'][0])
        for name, url in urls.items():
            self.assertEqual(url, '/' + name + '?v=' + hashlib.sha256(first['/' + name][0]).hexdigest())
        (self.root / 'app.js').write_bytes(b'console.log("new script");')
        second = gallery.load_static_assets(self.root)
        changed = self.urls(second['/'][0])
        self.assertNotEqual(urls['app.js'], changed['app.js'])
        self.assertEqual(urls['style.css'], changed['style.css'])
        (self.root / 'style.css').write_bytes(b'body { color: teal; }')
        third = self.urls(gallery.load_static_assets(self.root)['/'][0])
        self.assertEqual(changed['app.js'], third['app.js'])
        self.assertNotEqual(changed['style.css'], third['style.css'])

    def test_http_bundle_is_frozen_and_head_matches_get(self):
        base = self.start()
        html, headers = self.get(base)
        urls = self.urls(html)
        self.assertEqual(html, self.get(base, '/index.html')[0])
        self.assertEqual(headers['Cache-Control'], 'no-store')
        for name, url in urls.items():
            expected = (self.root / name).read_bytes()
            (self.root / name).write_bytes(b'changed on disk during deployment')
            body, headers = self.get(base, url)
            self.assertEqual(body, expected)
            self.assertEqual(self.get(base, '/' + name)[0], expected)
            self.assertEqual(headers['Cache-Control'], 'no-store')
            self.assertIn('charset=utf-8', headers['Content-Type'])
            head, head_headers = self.get(base, url, 'HEAD')
            self.assertEqual(head, b'')
            self.assertEqual(int(head_headers['Content-Length']), len(expected))
        self.assertEqual(self.get(base)[0], html)
        self.assertIn("frame-ancestors 'none'", headers['Content-Security-Policy'])

    def test_new_process_uses_new_url_without_reusing_cached_script(self):
        old = self.start()
        old_html, _ = self.get(old)
        old_url = self.urls(old_html)['app.js']
        old_body = self.get(old, old_url)[0]
        (self.root / 'app.js').write_bytes(b'console.log("new release");')
        new = self.start()
        new_url = self.urls(self.get(new)[0])['app.js']
        self.assertNotEqual(old_url, new_url)
        self.assertNotEqual(self.get(new, new_url)[0], old_body)
        self.assertEqual(self.get(old, old_url)[0], old_body)

    def test_catalog_images_csp_and_route_whitelist_are_preserved(self):
        base = self.start()
        body, headers = self.get(base, '/api/catalog')
        self.assertEqual(headers['Cache-Control'], 'no-cache')
        self.assertEqual(headers['Content-Type'], 'application/json; charset=utf-8')
        body, headers = self.get(base, '/images/fixture.png')
        self.assertTrue(body.startswith(b'\x89PNG'))
        self.assertEqual(headers['Cache-Control'], 'public, max-age=86400')
        for route in ('/missing.js?v=123', '/images/not-listed.png', '/%2e%2e/server.py'):
            with self.assertRaises(HTTPError) as error:
                self.get(base, route)
            self.assertEqual(error.exception.code, 404)


if __name__ == '__main__':
    unittest.main(verbosity=2)
