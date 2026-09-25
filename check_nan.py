from pathlib import Path
import duckdb
import numpy as np

ROOT = Path(r'c:\AmazonML2026\student_resource')
con = duckdb.connect()
con.execute("PRAGMA memory_limit='16GB'")
train = con.execute(f"SELECT * FROM read_parquet('{(ROOT / 'data_processed' / 'baseline_train.parquet').as_posix()}')").fetchnumpy()
cols = [c for c in train.keys() if c not in ('source1_entity_id', 'candidate_entity_id', 'candidate_source', 'label')]
for c in cols:
    arr = train[c].astype(np.float32)
    nan_count = np.isnan(arr).sum()
    inf_count = np.isinf(arr).sum()
    if nan_count or inf_count:
        print(c, 'nan', int(nan_count), 'inf', int(inf_count), 'min', float(np.nanmin(arr)), 'max', float(np.nanmax(arr)))
