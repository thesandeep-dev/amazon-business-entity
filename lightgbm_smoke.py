from pathlib import Path
import duckdb
import numpy as np
import lightgbm as lgb

ROOT = Path(r'c:\AmazonML2026\student_resource')
TRAIN_PATH = ROOT / 'data_processed' / 'baseline_train.parquet'
VALID_PATH = ROOT / 'data_processed' / 'baseline_valid.parquet'

con = duckdb.connect()
con.execute("PRAGMA memory_limit='16GB'")
con.execute(f"PRAGMA temp_directory='{(ROOT / 'duckdb_tmp').as_posix()}'")
train = con.execute(f"SELECT * FROM read_parquet('{TRAIN_PATH.as_posix()}') LIMIT 20000").fetchnumpy()
valid = con.execute(f"SELECT * FROM read_parquet('{VALID_PATH.as_posix()}') LIMIT 20000").fetchnumpy()
feature_columns = [c for c in train.keys() if c not in ('source1_entity_id', 'candidate_entity_id', 'candidate_source', 'label')]
X_train = np.column_stack([train[c].astype(np.float32) for c in feature_columns])
y_train = train['label'].astype(np.int8)
X_valid = np.column_stack([valid[c].astype(np.float32) for c in feature_columns])
y_valid = valid['label'].astype(np.int8)
model = lgb.LGBMClassifier(
    objective='binary',
    n_estimators=50,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=100,
    subsample=0.85,
    colsample_bytree=0.9,
    reg_lambda=2.0,
    random_state=42,
    n_jobs=1,
)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], callbacks=[lgb.early_stopping(10, verbose=False)])
print('ok', model.predict_proba(X_valid[:5]))
