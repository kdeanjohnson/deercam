import json
import sqlite3
import unittest
from datetime import date

from deercam import db, gallery


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(db.SCHEMA)
        self.conn.execute("INSERT INTO cameras(camera_id,name) VALUES('a','Creek'),('b','Gate')")

    def tearDown(self):
        self.conn.close()

    def photo(self, key, taken='2026-01-01T12:00:00', camera='a', **kw):
        self.conn.execute('INSERT INTO photos(photo_id,camera_id,taken_utc,path,meta_json) VALUES(?,?,?,?,?)',
                          (key, camera, taken, f'photos/{key}.jpg', json.dumps(kw)))

    def animal(self, photo, name, override=None, status='analyzed', match=None):
        self.conn.execute('INSERT INTO detections(photo_id,species,analysis_json,animal,status,match_status) VALUES(?,?,?,?,?,?)',
                          (photo, 'other', json.dumps({'other_species': name}), override, status, match))

    def test_old_bobcats_are_found_across_empty_months(self):
        self.photo('old', '2024-01-01T12:00:00')
        self.animal('old', 'bobcat')
        self.photo('new', '2026-12-24T12:00:00')
        result = gallery.page(self.conn, 1, animal='w:bobcat')
        self.assertEqual([x['id'] for x in result['photos']], ['old'])

    def test_human_labels_win_and_duplicate_animals_do_not_duplicate_photos(self):
        for key in ['corrected', 'double', 'rejected', 'tiny']:
            self.photo(key)
        self.animal('corrected', 'bobcat', override='turkey')
        self.animal('double', 'bobcat')
        self.animal('double', 'bobcat')
        self.animal('rejected', 'bobcat', match='rejected')
        self.animal('tiny', 'bobcat', status='too_small')
        self.assertEqual([x['id'] for x in gallery.page(self.conn, 1, animal='w:bobcat')['photos']], ['double'])
        self.assertEqual(gallery.page(self.conn, 1, animal='w:turkey')['photos'][0]['animals'][0]['label'], 'Turkey')

    def test_cursor_ties_and_new_arrivals_do_not_skip_or_repeat(self):
        for i in range(135):
            self.photo(f'{i:03}')
        first = gallery.page(self.conn, 1)
        self.photo('new-arrival', '2026-12-24T12:00:00')
        second = gallery.page(self.conn, 1, cursor=first['next'])
        third = gallery.page(self.conn, 1, cursor=second['next'])
        ids = [p['id'] for page in [first, second, third] for p in page['photos']]
        self.assertEqual(len(ids), 135)
        self.assertEqual(len(set(ids)), 135)
        self.assertIsNone(third['next'])

    def test_favorites_are_personal_and_combine_with_filters(self):
        self.photo('cat', camera='b')
        self.animal('cat', 'bobcat')
        self.conn.execute("INSERT INTO photo_favorites VALUES(1,'cat')")
        self.assertEqual(len(gallery.page(self.conn, 1, favorites=True, animal='w:bobcat', camera='b')['photos']), 1)
        self.assertEqual(gallery.page(self.conn, 2, favorites=True)['photos'], [])
        self.assertEqual(gallery.page(self.conn, 1, favorites=True, camera='a')['photos'], [])

    def test_date_uses_camera_day_at_midnight(self):
        self.photo('night', '2026-02-02T02:00:00', photoTimestamp='02012026200000')
        self.photo('later', '2026-02-02T16:00:00', photoTimestamp='02022026100000')
        result = gallery.page(self.conn, 1, through=date(2026, 2, 1))
        self.assertEqual([x['id'] for x in result['photos']], ['night'])
        self.assertEqual(result['photos'][0]['local'], '2026-02-01T20:00:00')

    def test_empty_filter_does_not_hide_other_archive_searches(self):
        self.photo('old')
        self.animal('old', 'bobcat')
        self.assertEqual(gallery.page(self.conn, 1, animal='w:fox')['photos'], [])
        self.assertEqual(len(gallery.page(self.conn, 1, animal='w:bobcat')['photos']), 1)

    def test_schema_upgrade_is_idempotent(self):
        self.photo('saved')
        self.conn.execute("INSERT INTO photo_favorites VALUES(1,'saved')")
        self.conn.executescript(db.SCHEMA)
        self.assertTrue(gallery.page(self.conn, 1)['photos'][0]['favorite'])


if __name__ == '__main__':
    unittest.main()
