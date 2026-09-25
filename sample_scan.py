import duckdb
from pathlib import Path
import importlib.util

ROOT = Path(r'c:\AmazonML2026\student_resource')
res = []

spec = importlib.util.spec_from_file_location('train_baseline', str(ROOT / 'src' / 'train_baseline.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

con = duckdb.connect()
con.execute("PRAGMA threads=2")
con.execute("PRAGMA memory_limit='16GB'")
con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")

# Build lookup table for counts
con.execute("""
CREATE OR REPLACE TEMP TABLE truth_lookup AS
SELECT source1_entity_id, TRIM(u.match_id) AS matched_entity_id
FROM read_csv(?, delim='\t', header=true)
CROSS JOIN UNNEST(STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')) AS u(match_id)
WHERE TRIM(u.match_id) <> ''
""", [str(ROOT / 'dataset' / 'train' / 'train_ground_truth.tsv')])

for valid_mod in [10, 20, 50, 100, 200]:
    for pos_mod in [3, 5, 10, 15, 20, 30, 50]:
        for neg_mod in [8, 10, 20, 30, 50, 100]:
            q = f"""
            SELECT COUNT(*)
            FROM read_parquet('{(ROOT / 'data_processed' / 'train_candidate_pairs.parquet').as_posix()}') c
            LEFT JOIN truth_lookup t ON c.source1_entity_id = t.source1_entity_id AND c.candidate_entity_id = t.matched_entity_id
            INNER JOIN read_parquet('{(ROOT / 'data_processed' / 'train_source1.parquet').as_posix()}') s ON c.source1_entity_id = s.entity_id
            INNER JOIN (
                SELECT entity_id, country_normalized, normalized_name, normalized_address, name_first_token, address_first_number
                FROM read_parquet('{(ROOT / 'data_processed' / 'train_source2.parquet').as_posix()}')
                UNION ALL
                SELECT entity_id, country_normalized, normalized_name, normalized_address, name_first_token, address_first_number
                FROM read_parquet('{(ROOT / 'data_processed' / 'train_source3.parquet').as_posix()}')
            ) x ON c.candidate_entity_id = x.entity_id
            WHERE hash(c.source1_entity_id) % 10 <> 0 AND (
                (t.matched_entity_id IS NOT NULL AND hash(c.source1_entity_id || '|' || c.candidate_entity_id) % {pos_mod} = 0) OR
                (t.matched_entity_id IS NULL AND hash(c.source1_entity_id || '|' || c.candidate_entity_id) % {neg_mod} = 0)
            )
            """
            try:
                n = con.execute(q).fetchone()[0]
            except Exception as e:
                n = f'ERR:{type(e).__name__}'
            if isinstance(n, int) and n < 2000000:
                print('valid_mod', valid_mod, 'pos_mod', pos_mod, 'neg_mod', neg_mod, 'rows', n)
