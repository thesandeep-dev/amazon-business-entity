import duckdb
from pathlib import Path
import importlib.util

ROOT = Path(r'c:\AmazonML2026\student_resource')

spec = importlib.util.spec_from_file_location('train_baseline', str(ROOT / 'src' / 'train_baseline.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for valid_mod in [100, 500, 1000, 2000]:
    for pos_mod in [50, 100, 200, 500]:
        for neg_mod in [100, 200, 500, 1000]:
            con = duckdb.connect()
            con.execute("PRAGMA threads=2")
            con.execute("PRAGMA memory_limit='16GB'")
            con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")
            mod.prepare_truth_lookup(con)
            q_valid = mod.make_feature_query('valid').replace('% 100 = 0', f'% {valid_mod} = 0')
            q_train = mod.make_feature_query('train').replace('% 50 = 0', f'% {pos_mod} = 0').replace('% 100 = 0', f'% {neg_mod} = 0')
            try:
                n_valid = con.execute(f'SELECT COUNT(*) FROM ({q_valid}) q').fetchone()[0]
                n_train = con.execute(f'SELECT COUNT(*) FROM ({q_train}) q').fetchone()[0]
            except Exception as e:
                print('count ERR', valid_mod, pos_mod, neg_mod, type(e).__name__, e)
                continue
            if n_valid < 200000 and n_train < 200000:
                try:
                    v = con.execute(f'SELECT * FROM ({q_valid}) q').fetchnumpy()
                    t = con.execute(f'SELECT * FROM ({q_train}) q').fetchnumpy()
                    print('SUCCESS', valid_mod, pos_mod, neg_mod, 'train', n_train, 'valid', n_valid)
                    raise SystemExit
                except Exception as e:
                    print('fetch ERR', valid_mod, pos_mod, neg_mod, 'train', n_train, 'valid', n_valid, type(e).__name__, e)
                    continue
print('done')
