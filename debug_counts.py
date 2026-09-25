import duckdb
from pathlib import Path
import importlib.util

ROOT = Path(r'c:\AmazonML2026\student_resource')
CANDIDATES = ROOT / 'data_processed' / 'train_candidate_pairs.parquet'

spec = importlib.util.spec_from_file_location('train_baseline', str(ROOT / 'src' / 'train_baseline.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

q = mod.make_feature_query('train')
print('train_query_len', len(q))
con = duckdb.connect()
con.execute("PRAGMA threads=4")
con.execute("PRAGMA memory_limit='12GB'")
con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")
for label, sql in [
    ('train_count', f"SELECT COUNT(*) FROM ({q}) q"),
    ('valid_count', f"SELECT COUNT(*) FROM ({mod.make_feature_query('valid')}) q"),
    ('candidate_count', f"SELECT COUNT(*) FROM read_parquet('{CANDIDATES.as_posix()}')"),
]:
    try:
        print(label, con.execute(sql).fetchone()[0])
    except Exception as e:
        print('ERROR', label, type(e).__name__, e)
