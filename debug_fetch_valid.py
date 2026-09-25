import duckdb
from pathlib import Path
import importlib.util

ROOT = Path(r'c:\AmazonML2026\student_resource')

spec = importlib.util.spec_from_file_location('train_baseline', str(ROOT / 'src' / 'train_baseline.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

con = duckdb.connect()
con.execute("PRAGMA threads=2")
con.execute("PRAGMA memory_limit='16GB'")
con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")
mod.prepare_truth_lookup(con)
train_q = mod.make_feature_query('train')
valid_q = mod.make_feature_query('valid')
train_table = con.execute(f"SELECT * FROM ({train_q}) q").fetchnumpy()
print('train rows', len(train_table['label']))
valid_table = con.execute(f"SELECT * FROM ({valid_q}) q").fetchnumpy()
print('valid rows', len(valid_table['label']))
print('keys', list(valid_table.keys())[:5])
