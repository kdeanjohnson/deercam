"""Paged access to the saved photo archive; favorites belong to a user in this ranch."""
import json
from datetime import datetime, timezone

from . import wildlife


def labels(row):
    try:
        analysis = json.loads(row['analysis_json'] or '{}')
    except (ValueError, TypeError):
        analysis = {}
    kind = ('other' if row['species'] == 'other' else row['sex']
            if row['sex'] in ('buck', 'doe', 'fawn') else 'deer'
            if row['species'] == 'deer' else 'animal')
    animal = (row['animal'] or wildlife.classify(analysis.get('other_species'))) if kind == 'other' else None
    buck = row['buck'] if not row['generic'] else None
    return {'id': row['id'], 'kind': kind, 'animal': animal, 'buck': buck,
            'label': buck or (wildlife.KINDS.get(animal, wildlife.KINDS['other'])[0]
                             if kind == 'other' else kind.capitalize())}


def capture_date(meta, taken):
    try:
        return datetime.strptime(json.loads(meta or '{}')['photoTimestamp'], '%m%d%Y%H%M%S').isoformat()
    except (ValueError, KeyError, TypeError):
        return taken[:19]


def page(conn, user_id, *, camera='', animal='all', favorites=False, through=None, cursor=None, limit=60):
    conn.create_function('wildlife_kind', 1, wildlife.classify, deterministic=True)
    conn.create_function('capture_date', 2, capture_date, deterministic=True)
    where, args = ['p.path IS NOT NULL'], [user_id]
    if camera:
        where.append('p.camera_id=?')
        args.append(camera)
    if favorites:
        where.append('f.photo_id IS NOT NULL')
    if through:
        where.append('substr(capture_date(p.meta_json,p.taken_utc),1,10)<=?')
        args.append(through.isoformat())
    if cursor:
        where.append('(p.taken_utc,p.photo_id)<(?,?)')
        args.extend(cursor)
    if animal != 'all':
        condition = ''
        if animal.startswith('w:'):
            condition = " AND d.species='other' AND COALESCE(NULLIF(d.animal,''),wildlife_kind(json_extract(CASE WHEN json_valid(d.analysis_json) THEN d.analysis_json ELSE '{}' END,'$.other_species')))=?"
            args.append(animal[2:])
        elif animal != 'animals':
            condition = ' AND d.sex=?'
            args.append(animal)
        where.append("EXISTS (SELECT 1 FROM detections d WHERE d.photo_id=p.photo_id AND d.status<>'too_small' AND d.match_status IS NOT 'rejected'" + condition + ')')
    rows = conn.execute('SELECT p.*, f.photo_id IS NOT NULL AS favorite, c.name AS camera_name '
                        'FROM photos p LEFT JOIN cameras c USING(camera_id) '
                        'LEFT JOIN photo_favorites f ON f.photo_id=p.photo_id AND f.user_id=? WHERE '
                        + ' AND '.join(where) + ' ORDER BY p.taken_utc DESC,p.photo_id DESC LIMIT ?',
                        (*args, limit + 1)).fetchall()
    more = len(rows) > limit
    rows = rows[:limit]
    by_photo = {}
    if rows:
        ids = [r['photo_id'] for r in rows]
        for d in conn.execute("SELECT d.*, b.name AS buck,b.generic FROM detections d LEFT JOIN bucks b "
                              "ON b.id=d.buck_id AND d.match_status IN ('auto','confirmed') WHERE d.photo_id IN ("
                              + ','.join('?' for _ in ids) + ") AND d.status<>'too_small' AND d.match_status IS NOT 'rejected'", ids):
            by_photo.setdefault(d['photo_id'], []).append(labels(d))
    items = []
    for r in rows:
        local = capture_date(r['meta_json'], r['taken_utc'])
        stamp = datetime.fromisoformat(r['taken_utc'].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        items.append({'id': r['photo_id'], 'src': '/media/' + r['path'], 't': stamp.timestamp() * 1000,
                      'camera_id': r['camera_id'], 'camera_name': r['camera_name'] or r['camera_id'],
                      'local': local, 'favorite': bool(r['favorite']), 'animals': by_photo.get(r['photo_id'], [])})
    return {'photos': items, 'next': [rows[-1]['taken_utc'], rows[-1]['photo_id']] if more else None}
