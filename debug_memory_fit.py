import duckdb
from pathlib import Path
import importlib.util

ROOT = Path(r'c:\AmazonML2026\student_resource')

spec = importlib.util.spec_from_file_location('train_baseline', str(ROOT / 'src' / 'train_baseline.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
q = mod.make_feature_query('train')
for mem in ['12GB', '14GB', '16GB', '20GB']:
    con = duckdb.connect()
    con.execute('PRAGMA threads=2')
    con.execute(f"PRAGMA memory_limit='{mem}'")
    con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")
    try:
        n = con.execute(f"SELECT COUNT(*) FROM ({q}) q").fetchone()[0]
        print(mem, n)
    except Exception as e:
        print(mem, type(e).__name__, e)
