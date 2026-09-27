"""Leakage-safe threshold check for V2 on an unseen hash fold.

V2 trained on source IDs with hash(id) % 10 != 0, so fold 1 is outside both its
training and threshold-selection fold (fold 0).  This script never writes models
or submission outputs.
"""
import json
from pathlib import Path
import duckdb
import lightgbm as lgb
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_v2 as v2

FOLD = 1
OUT = ROOT / "experiments" / "v2_holdout_fold1.json"

con = duckdb.connect()
con.execute("PRAGMA threads=2")
con.execute("PRAGMA memory_limit='8GB'")
v2.prepare_truth_lookup(con)
query = v2.make_feature_query_v2("valid", v2.CANDIDATES_V2).replace(
    "hash(c.source1_entity_id) % 100 = 0", f"hash(c.source1_entity_id) % 100 = {FOLD}"
)
data = con.execute(f"SELECT * FROM ({query}) q").fetchnumpy()
model = lgb.Booster(model_file=(ROOT / "models" / "v2_lgbm.txt").as_posix())
X = np.column_stack([data[c].astype(np.float32) for c in v2.FEATURE_COLUMNS_V2])
scores = model.predict(X)
truth = dict(con.execute(f"""
SELECT source1_entity_id, count(*) FROM truth_lookup
WHERE hash(source1_entity_id) % 100 = {FOLD} GROUP BY 1
""").fetchall())
all_s1 = [r[0] for r in con.execute(f"""
SELECT entity_id FROM read_parquet('{v2.S1.as_posix()}')
WHERE hash(entity_id) % 100 = {FOLD}
""").fetchall()]
rows = []
for threshold in np.arange(0.85, 0.981, 0.005):
    pred, tp = {}, {}
    for sid, score, label in zip(data['source1_entity_id'], scores, data['label']):
        if score >= threshold:
            pred[sid] = pred.get(sid, 0) + 1
            if label: tp[sid] = tp.get(sid, 0) + 1
    rows.append({'threshold': round(float(threshold), 3),
                 'macro_f05': v2.compute_macro_f05(all_s1, truth, pred, tp),
                 'predicted_pairs': sum(pred.values()), 'true_positives': sum(tp.values())})
result = {'fold': FOLD, 'validation_s1_entities': len(all_s1), 'candidate_pairs': len(scores),
          'candidate_recall_pct': 100 * sum(data['label']) / max(sum(truth.values()), 1),
          'results': rows, 'best': max(rows, key=lambda x: x['macro_f05'])}
OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
