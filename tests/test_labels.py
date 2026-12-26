import json
import sqlite3
import unittest
from datetime import datetime, timedelta, timezone

from deercam import db, labels


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(db.SCHEMA)
        for table, column, decl in db.MIGRATIONS:
            if column not in {r['name'] for r in self.conn.execute(f'PRAGMA table_info({table})')}:
                self.conn.execute(f'ALTER TABLE {table} ADD COLUMN {column} {decl}')
        self.conn.execute("INSERT INTO cameras(camera_id,name) VALUES('a','Creek')")
        self.conn.execute("INSERT INTO bucks(id,name,generic) VALUES(1,'Tall Boy',0),(2,'Buck #1',1)")

    def tearDown(self):
        self.conn.close()

    def animal(self, days=1, species='deer', sex='unknown', said='', **more):
        taken = f'{datetime.now(timezone.utc) - timedelta(days=days):%Y-%m-%dT%H:%M:%S}'
        n = self.conn.execute('SELECT COUNT(*) FROM photos').fetchone()[0]
        self.conn.execute("INSERT INTO photos(photo_id,camera_id,taken_utc,path) VALUES(?,'a',?,?)", (str(n), taken, f'{n}.jpg'))
        row = {'photo_id': str(n), 'species': species, 'sex': sex, 'status': 'analyzed', 'crop_path': f'c{n}.jpg',
               'analysis_json': json.dumps({'other_species': said})} | more
        return self.conn.execute(f"INSERT INTO detections({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values())).lastrowid

    def test_only_recent_unchecked_labels_newest_first(self):
        old, doe, fawn = self.animal(30, sex='doe'), self.animal(2, sex='doe'), self.animal(1, sex='fawn')
        self.animal(sex='doe', reviewed_at='2026-01-01')
        self.animal(sex='buck', match_status='review')  # Review asks about him
        self.animal(sex='buck', match_status='confirmed', buck_id=1)
        self.animal(sex='buck', match_status='rejected')
        self.animal(status='too_small')
        self.assertEqual([r['id'] for r in labels.page(self.conn, 7)], [fawn, doe])
        self.assertEqual([r['id'] for r in labels.page(self.conn, 60, 'doe')], [doe, old])
        self.assertEqual(labels.counts(self.conn, 7), {'buck': 0, 'doe': 1, 'fawn': 1, 'unclear': 0, 'other': 0, 'all': 2})

    def test_words(self):
        self.animal(5, sex='buck', match_status='auto', buck_id=1)
        self.animal(4, sex='buck', match_status='auto', buck_id=2)
        self.animal(3)
        self.animal(2, species='other', said='bobcat')
        self.animal(1, species='other', said='bobcat', animal='fox')
        self.assertEqual([labels.text(r) for r in labels.page(self.conn, 7)], ['Fox', 'Bobcat', 'Deer, unclear', 'Buck', 'Tall Boy'])

    def test_fixing(self):
        i = self.animal(sex='buck', match_status='auto', buck_id=1, match_confidence=.9)
        get = lambda: tuple(self.conn.execute('SELECT species,animal,sex,buck_id,match_status,match_confidence FROM detections WHERE id=?', (i,)).fetchone())
        for label, want in [('doe', ('deer', None, 'doe', None, None, None)), ('buck', ('deer', None, 'buck', None, 'review', None)),
                            ('hog', ('other', 'hog', None, None, None, None)), ('unclear', ('deer', None, 'unknown', None, None, None))]:
            labels.fix(self.conn, [i], label)
            self.assertEqual(get(), want)
        with self.assertRaises(ValueError):
            labels.fix(self.conn, [i], 'unicorn')


if __name__ == '__main__':
    unittest.main()
