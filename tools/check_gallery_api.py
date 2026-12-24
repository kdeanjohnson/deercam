"""Exercise authenticated Gallery routes against disposable ranch databases."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

with tempfile.TemporaryDirectory() as root:
    os.environ['DATA_DIR'] = root
    with contextlib.redirect_stdout(io.StringIO()):
        from deercam.web.app import app
    from deercam import accounts, db, ranches
    from fastapi.testclient import TestClient

    a, b = ranches.create('First'), ranches.create('Second')
    for rid in [a, b]:
        with ranches.use(rid), db.session() as conn:
            conn.execute("INSERT INTO cameras(camera_id) VALUES('camera')")
            conn.execute("INSERT INTO photos(photo_id,camera_id,taken_utc,path) VALUES('same-id','camera','2024-01-01T12:00:00','photos/old.jpg')")
            conn.execute("INSERT INTO detections(photo_id,species,analysis_json) VALUES('same-id','other','{\"other_species\":\"bobcat\"}')")
    client = TestClient(app)
    assert client.get('/api/gallery').status_code == 401
    assert client.post('/api/gallery/favorite', json={'photo_id': 'same-id', 'favorite': True}).status_code == 401
    user = {'id': 10, 'username': 'test', 'name': 'Test', 'admin': False}
    with patch.object(accounts, 'user_for', return_value=user), patch.object(accounts, 'ranches_for', return_value={a: 'viewer', b: 'viewer'}):
        client.cookies.set('ranch', a)
        assert client.get('/api/gallery?animal=w:bobcat').json()['photos'][0]['id'] == 'same-id'
        for _ in range(2):
            assert client.post('/api/gallery/favorite', json={'photo_id': 'same-id', 'favorite': True}).status_code == 200
        assert len(client.get('/api/gallery?favorites=true').json()['photos']) == 1
        client.cookies.set('ranch', b)
        assert client.get('/api/gallery?favorites=true').json()['photos'] == []
        client.cookies.set('ranch', a)
        user['id'] = 11
        assert client.get('/api/gallery?favorites=true').json()['photos'] == []
        user['id'] = 10
        assert client.post('/api/gallery/favorite', json={'photo_id': 'missing', 'favorite': True}).status_code == 404
        for query in ['cursor=invalid', 'cursor=%5B1,2%5D', 'animal=bad', 'through=bad']:
            assert client.get('/api/gallery?' + query).status_code == 422
        assert client.post('/api/gallery/favorite', json={'photo_id': 'same-id', 'favorite': False}).status_code == 200
        assert client.get('/api/gallery?favorites=true').json()['photos'] == []
    with patch.object(accounts, 'user_for', return_value=user), patch.object(accounts, 'ranches_for', return_value={}):
        assert client.get('/api/gallery').status_code == 403
    client.close()
print('Gallery API passed: authentication, viewer favorites, user/ranch isolation, validation and idempotent writes.')
