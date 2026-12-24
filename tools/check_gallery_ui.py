"""Headless phone interaction checks with fixture data; no server or real account needed."""
import json
import os
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from playwright.sync_api import sync_playwright, expect

root = Path(__file__).resolve().parents[1]
end = 1798113600000
favorites = set()
items = [{'id': str(i), 'src': f'/media/photos/{i}.jpg', 't': 1704110400000 - i * 60000,
          'camera_id': 'a', 'camera_name': 'Creek', 'local': '2024-01-01T12:00:00',
          'favorite': False, 'animals': [{'id': i, 'kind': 'other', 'animal': 'bobcat', 'buck': None, 'label': 'Bobcat'}]}
         for i in range(65)]
queries = []


def route(r):
    u = urlparse(r.request.url)
    path, q = u.path, parse_qs(u.query)
    if path == '/':
        return r.fulfill(body=(root / 'deercam/web/index.html').read_text(encoding='utf-8'), content_type='text/html')
    if path == '/static/predict.js':
        return r.fulfill(body=(root / 'deercam/web/static/predict.js').read_text(encoding='utf-8'), content_type='application/javascript')
    if path == '/api/gallery/favorite':
        body = r.request.post_data_json
        (favorites.add if body['favorite'] else favorites.discard)(body['photo_id'])
        data = {'favorite': body['favorite']}
    elif path == '/api/gallery':
        queries.append(q)
        found = [] if q.get('animal') == ['w:fox'] else [x | {'favorite': x['id'] in favorites} for x in items]
        if q.get('favorites') == ['true']:
            found = [x for x in found if x['favorite']]
        offset = int(json.loads(q['cursor'][0])[1]) if 'cursor' in q else 0
        data = {'photos': found[offset:offset + 60], 'next': ['2024-01-01T12:00:00', '60'] if offset + 60 < len(found) else None}
    else:
        data = {
            '/api/me': {'user': {'id': 1, 'name': 'Test', 'admin': True}, 'role': 'owner', 'ranches': ['r']},
            '/api/ranches': [{'id': 'r', 'name': 'Ranch', 'current': True}],
            '/api/seasons': [{'season': 2026, 'label': '2026', 'current': True}],
            '/api/settings': {'setup_done': True}, '/api/stats': {'photos': 100, 'review': 0},
            '/api/identify': {'running': False}, '/api/camera-health': {'cameras': {}},
            '/api/timeline': {'cameras': [{'camera_id': 'a', 'name': 'Creek', 'lat': 30, 'lon': -98}],
                              'photos': [[end, 0, '/media/photos/recent.jpg']], 'animals': [], 'weather': [],
                              'offsets': [[end - 30 * 86400000, -360]], 'start': end - 30 * 86400000, 'end': end,
                              'wildlife': [{'key': 'bobcat', 'plural': 'Bobcats'}, {'key': 'fox', 'plural': 'Foxes'}]},
        }.get(path)
        if data is None:
            return r.fulfill(status=204)
    r.fulfill(json=data)


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=os.environ.get('PLAYWRIGHT_CHROMIUM_EXECUTABLE'))
    page = browser.new_page(viewport={'width': 390, 'height': 844}, is_mobile=True, has_touch=True)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.route('**/*', route)
    page.goto('http://gallery.test/#photos')
    expect(page.locator('#gallery-animal')).to_be_visible()
    # The Map tab's panels share this page; none may show here, and the filters sit clear of the header.
    for panel in ('#tl-map', '#tl-panel', '#tlm-top', '#tlm-right'):
        expect(page.locator(panel)).to_be_hidden()
    assert page.evaluate("document.querySelector('.g-row').getBoundingClientRect().top >= document.querySelector('#top').getBoundingClientRect().bottom")
    assert page.evaluate("[...document.querySelectorAll('.g-pill')].every(e => e.offsetHeight >= 44 && e.offsetWidth >= 44)")
    expect(page.locator('#gallery-reset')).to_be_hidden()
    page.select_option('#gallery-animal', 'w:bobcat')
    expect(page.locator('.tlf-ph')).to_have_count(60)
    page.locator('.tlf-ph img').first.click()
    expect(page.locator('#lightbox [data-favorite]')).to_be_visible()
    page.locator('#lightbox [data-favorite]').click()
    expect(page.locator('#lightbox [data-favorite]')).to_have_attribute('aria-pressed', 'true')
    page.evaluate('lbClose()')
    page.click('#gallery-favorites')
    expect(page.locator('.tlf-ph')).to_have_count(1)
    page.locator('.tlf-ph > [data-favorite]').click()
    expect(page.locator('.tlf-ph')).to_have_count(0)
    page.click('#gallery-reset')
    page.select_option('#gallery-animal', 'w:fox')
    expect(page.locator('#tlf-end')).to_contain_text('No saved photos match')
    expect(page.locator('#gallery-animal option[value="w:bobcat"]')).to_have_count(1)
    page.select_option('#gallery-animal', 'w:bobcat')
    page.fill('#gallery-date', '2024-01-01')
    page.locator('#gallery-date').blur()
    expect(page.locator('.tlf-ph')).to_have_count(60)
    page.locator('#gallery-more').click()
    expect(page.locator('.tlf-ph')).to_have_count(65)
    assert any(q.get('through') == ['2024-01-01'] for q in queries)
    page.evaluate("document.querySelector('#tl-feed').scrollTop=1000")
    page.wait_for_timeout(50)
    old_top = page.locator('#tl-feed').evaluate('(e)=>e.scrollTop')
    page.evaluate('tlFeed()')
    assert page.locator('#tl-feed').evaluate('(e)=>e.scrollTop') == old_top
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.click('#tabs [data-go="map"]')
    expect(page.locator('#tl-map')).to_be_visible()
    expect(page.locator('#tlm-top')).to_be_visible()
    expect(page.locator('#tl-feed')).to_be_hidden()
    page.click('#tabs [data-go="photos"]')
    expect(page.locator('#tl-map')).to_be_hidden()
    assert page.locator('#tl-feed').evaluate('(e)=>e.scrollTop') == old_top
    errors = [e for e in errors if e != 'L is not defined']  # the map library is a CDN script, stubbed out here
    assert not errors, errors
    browser.close()
print('Phone Gallery passed: archive filters, paging, favorites in grid/fullscreen, empty results, date and scroll retention.')
