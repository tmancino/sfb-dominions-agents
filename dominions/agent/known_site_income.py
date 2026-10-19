"""Gross base yields from revealed site IDs; not decoded actual province income."""
import sqlite3

PATHS = tuple('FAWESDNGB')


def observed_site_yields(records, database):
    with sqlite3.connect(database) as db:
        sites = {int(row[0]): dict(zip(PATHS, (int(v or 0) for v in row[1:])))
                 for row in db.execute('SELECT id,F,A,W,E,S,D,N,G,B FROM MagicSites')}
    result = {}
    for record in records:
        known = [int(s) for s in record.sites if int(s) in sites]
        unknown = [int(s) for s in record.sites if int(s) not in sites]
        yields = {path: sum(sites[s][path] for s in known) for path in PATHS}
        result[record.province_id] = {
            'gems': sum(v for path, v in yields.items() if path != 'B'),
            'blood_slaves': yields['B'], 'by_path': yields,
            'known_site_ids': known, 'unknown_site_ids': unknown,
            'basis': 'revealed-site base yields; hidden sites and income modifiers unmeasured',
        }
    return result
