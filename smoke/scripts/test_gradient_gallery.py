"""Run from a local machine with Playwright; gallery may be reached via SSH forwarding."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-tasks', type=int)
    parser.add_argument('--expected-plots', type=int)
    parser.add_argument('--expect-difference', action='store_true')
    args = parser.parse_args()
    root = args.url.rstrip('/')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    checks, errors = [], []
    def get(route):
        with urlopen(root + route, timeout=25) as response:
            return response.read()
    catalog = json.loads(get('/api/catalog'))
    health = json.loads(get('/api/health'))
    assert health['status'] == 'ok'
    assert len(catalog['normalizations']) == 3
    if args.expected_tasks is not None:
        assert len(catalog['tasks']) == args.expected_tasks
    if args.expected_plots is not None:
        assert catalog['plot_count'] == args.expected_plots
    assert catalog['image_count'] == catalog['plot_count'] * (6 if args.expect_difference else 3)
    checks.append('catalog health and three complete modes')
    for plot in catalog['plots']:
        assert len(plot['variants']) == 3
        for stage in ('before', 'after'):
            assert plot['statistics'][stage] is not None
    checks.append('all catalog parameters expose raw statistics and three variants')
    for task in catalog['tasks']:
        plot = next(p for p in catalog['plots'] if p['task'] == task['id'])
        groups = [plot['variants']] + ([plot['differences']] if args.expect_difference else [])
        for mode, variant in [(mode, variant) for group in groups for mode, variant in group.items()]:
            data = get(variant['url'])
            assert data.startswith(b'\x89PNG\r\n\x1a\n')
            assert hashlib.sha256(data).hexdigest() == variant['sha256']
    checks.append('each task and each mode serves the registered PNG checksum')
    for path in ('/images/motion/not-listed.png','/images/motion/%2e%2e/manifest.json','/api/../../gradients.safetensors'):
        try:
            get(path)
        except HTTPError as error:
            assert error.code == 404
        else:
            raise AssertionError('Expected 404: ' + path)
    checks.append('unlisted and traversal routes rejected')
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1500,'height':1100})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
        page.goto(root, wait_until='networkidle')
        page.locator('.card').first.wait_for()
        assert page.locator('#normalization').input_value() == 'shared-symlog'
        assert 'shared-symlog' in page.locator('.card img').first.get_attribute('src')
        page.wait_for_function("() => document.querySelector('.card img').complete && document.querySelector('.card img').naturalWidth > 0")
        raw = page.locator('.card .raw-statistics').first.inner_text()
        assert 'RMS' in raw and 'P99' in raw
        page.screenshot(path=str(output/'desktop.png'),full_page=False)
        checks.append('default shared-symlog and raw statistics display')
        for mode in ('independent-linear','shared-linear','shared-symlog'):
            page.select_option('#normalization', mode)
            assert mode in page.url
            assert mode in page.locator('.card img').first.get_attribute('src')
            assert page.locator('.card .raw-statistics').first.inner_text() == raw
            if mode == 'independent-linear':
                assert '不能比较绝对梯度' in page.locator('#mode-description').inner_text()
        checks.append('three gallery modes preserve raw statistics and update URL/image')
        if args.expect_difference:
            controls = page.locator('.normalization-controls')
            a = page.locator('#normalization').bounding_box()
            b = page.locator('#view').bounding_box()
            assert abs(a['y'] - b['y']) < 3, (a, b)
            for content in ('difference','comparison'):
                page.select_option('#view', content)
                for mode in ('independent-linear','shared-linear','shared-symlog'):
                    page.select_option('#normalization', mode)
                    assert page.locator('#view').input_value() == content
                    assert page.locator('#viewer-view').input_value() == content
                    image = page.locator('.card img').first
                    assert ('/difference/' in image.get_attribute('src')) == (content == 'difference')
                    assert mode in image.get_attribute('src')
                    page.wait_for_function("() => document.querySelector('.card img').complete && document.querySelector('.card img').naturalWidth > 0")
                    text = page.locator('.card .raw-statistics').first.inner_text()
                    assert ('after − before' in text) == (content == 'difference')
                    assert 'view=' + content in page.url and 'norm=' + mode in page.url
                    if content == 'difference':
                        assert 'after − before' in page.locator('#mode-description').inner_text()
            page.select_option('#view','difference')
            page.select_option('#normalization','independent-linear')
            page.reload(wait_until='networkidle')
            assert page.locator('#view').input_value() == 'difference'
            assert page.locator('#normalization').input_value() == 'independent-linear'
            page.screenshot(path=str(output/'difference-desktop.png'))
            checks.append('six combinations, side-by-side controls, correct descriptions and URL persistence')
        page.locator('.image-button').first.click()
        assert page.locator('#viewer').evaluate('(e) => e.open')
        if args.expect_difference:
            page.select_option('#viewer-view','comparison')
            assert page.locator('#view').input_value() == 'comparison'
            assert '/difference/' not in page.locator('#viewer-image').get_attribute('src')
            page.select_option('#viewer-view','difference')
            assert page.locator('#view').input_value() == 'difference'
            assert '/difference/' in page.locator('#viewer-image').get_attribute('src')
        page.select_option('#viewer-normalization', 'independent-linear')
        assert page.locator('#normalization').input_value() == 'independent-linear'
        assert 'independent-linear' in page.locator('#viewer-image').get_attribute('src')
        assert 'independent-linear' in page.locator('#download').get_attribute('download')
        assert page.locator('#download').get_attribute('href') == page.locator('#viewer-image').get_attribute('src')
        page.select_option('#viewer-normalization', 'shared-symlog')
        page.locator('#zoom').fill('150')
        page.locator('#zoom').dispatch_event('input')
        assert page.locator('#zoom-value').inner_text() == '150%'
        assert page.locator('#viewer-image').evaluate('(e) => e.style.width') == '150%'
        page.locator('#zoom').fill('100')
        page.locator('#zoom').dispatch_event('input')
        page.screenshot(path=str(output/'viewer.png'))
        checks.append('viewer mode sync, selected-mode download and zoom')
        parameter = page.locator('#viewer-parameter').inner_text()
        page.locator('#viewer-next').focus()
        page.keyboard.press('ArrowRight')
        assert page.locator('#viewer-parameter').inner_text() != parameter
        page.locator('#viewer-previous').focus()
        page.keyboard.press('ArrowLeft')
        assert page.locator('#viewer-parameter').inner_text() == parameter
        page.keyboard.press('Escape')
        assert not page.locator('#viewer').evaluate('(e) => e.open')
        checks.append('keyboard next/previous and Escape')
        page.select_option('#normalization','independent-linear')
        page.reload(wait_until='networkidle')
        assert page.locator('#normalization').input_value() == 'independent-linear'
        page.locator('[data-task="all"]').click()
        page.select_option('#layer','0')
        page.select_option('#module','q_proj')
        page.select_option('#factor','A')
        assert page.locator('.card').count() == len(catalog['tasks'])
        page.reload(wait_until='networkidle')
        assert 'task=all' in page.url and 'norm=independent-linear' in page.url
        assert page.locator('.card').count() == len(catalog['tasks'])
        checks.append('cross-task filtering and mode survive refresh')
        page.locator('#search').fill('there-is-no-such-parameter')
        page.locator('#empty').wait_for(state='visible')
        page.locator('#empty-reset').click()
        assert page.locator('.card').count() > 0
        assert page.locator('#normalization').input_value() == 'independent-linear'
        checks.append('empty state and reset preserve selected display mode')
        mobile = browser.new_page(viewport={'width':390,'height':844},is_mobile=True,device_scale_factor=1)
        mobile.on('pageerror', lambda error: errors.append(str(error)))
        mobile.goto(root,wait_until='networkidle')
        mobile.wait_for_function("() => document.querySelector('.card img').complete && document.querySelector('.card img').naturalWidth > 0")
        assert mobile.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        if args.expect_difference:
            mobile.select_option('#view','difference')
        mobile.select_option('#normalization','independent-linear')
        assert mobile.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        mobile.select_option('#normalization','shared-symlog')
        mobile.locator('.card img').evaluate_all('(images) => images.forEach(img => img.loading = "eager")')
        mobile.wait_for_function("() => Array.from(document.querySelectorAll('.card img')).every(img => img.complete && img.naturalWidth > 0)")
        mobile.locator('.card img').evaluate_all('(images) => Promise.all(images.map(img => img.decode()))')
        for card in mobile.locator('.card').all():
            card.scroll_into_view_if_needed()
            mobile.evaluate('() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))')
        mobile.evaluate('window.scrollTo(0, 0)')
        mobile.evaluate('() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))')
        mobile.screenshot(path=str(output/'mobile.png'),full_page=True)
        checks.append('mobile mode switch without document horizontal overflow')
        if args.expect_difference:
            page.goto(root+'?view=unknown&norm=unknown',wait_until='networkidle')
            assert page.locator('#view').input_value() == 'comparison'
            assert page.locator('#normalization').input_value() == 'shared-symlog'
            checks.append('invalid URL choices recover to comparison and default color mode')
        assert not errors, errors
        checks.append('no browser JavaScript or console errors')
        browser.close()
    result={'checks':checks,'passed':len(checks),'browser_errors':errors,'tasks':len(catalog['tasks']),'plots':catalog['plot_count'],'images':catalog['image_count'],'url':root}
    (output/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
