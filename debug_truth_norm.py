import duckdb
from pathlib import Path
import importlib.util

ROOT = Path(r'c:\AmazonML2026\student_resource')
con = duckdb.connect()
con.execute("PRAGMA threads=2")
con.execute("PRAGMA memory_limit='16GB'")
con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")
con.execute("CREATE OR REPLACE TEMP TABLE truth_norm AS SELECT source1_entity_id, TRIM(u.match_id) AS matched_entity_id FROM read_csv(?, delim='\\t', header=true) CROSS JOIN UNNEST(STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')) AS u(match_id) WHERE TRIM(u.match_id) <> ''", [str(ROOT / 'dataset' / 'train' / 'train_ground_truth.tsv')])
print('truth rows', con.execute('SELECT COUNT(*) FROM truth_norm').fetchone()[0])

spec = importlib.util.spec_from_file_location('train_baseline', str(ROOT / 'src' / 'train_baseline.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

query = mod.make_feature_query('train').replace("LEFT JOIN LATERAL (\n            SELECT\n                TRIM(u.match_id) AS matched_entity_id\n            FROM UNNEST(\n                STRING_SPLIT(\n                    COALESCE(g.matched_entity_ids, ''),\n                    ','\n                )\n            ) AS u(match_id)\n            WHERE TRIM(u.match_id) =\n                  c.candidate_entity_id\n            LIMIT 1\n        ) t\n            ON TRUE", "LEFT JOIN truth_norm t ON t.source1_entity_id = c.source1_entity_id AND t.matched_entity_id = c.candidate_entity_id")
print('query len', len(query))
try:
    print('train_count', con.execute(f'SELECT COUNT(*) FROM ({query}) q').fetchone()[0])
except Exception as e:
    print(type(e).__name__, e)
