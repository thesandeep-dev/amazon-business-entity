"""
train_v2.py  –  Train an improved LightGBM model on expanded v2 candidates.

Reads:  data_processed/train_candidate_pairs_v2.parquet
Saves:  models/v2_lgbm.txt
        models/v2_threshold.json

Does NOT overwrite models/baseline_lgbm.txt or models/baseline_threshold.json.
"""
from pathlib import Path
import gc
import json
import os
import time

import duckdb
import numpy as np
import lightgbm as lgb


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("DATASET_DIR", ROOT / "official_dataset"))

CANDIDATES_V2 = ROOT / "data_processed" / "train_candidate_pairs_v2.parquet"
GROUND_TRUTH = DATASET_DIR / "train" / "train_ground_truth.tsv"

S1 = ROOT / "data_processed" / "train_source1.parquet"
S2 = ROOT / "data_processed" / "train_source2.parquet"
S3 = ROOT / "data_processed" / "train_source3.parquet"

MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "v2_lgbm.txt"
THRESHOLD_FILE = MODEL_DIR / "v2_threshold.json"

# 17 original features + 13 new features = 30 total
FEATURE_COLUMNS_V2 = [
    # ── Original 17 ────────────────────────────────────────────────────────────
    "candidate_source_code",
    "block_count",
    "block_exact_name",
    "block_exact_address",
    "block_name_number",
    "same_country",
    "exact_name",
    "name_prefix4",
    "name_prefix6",
    "same_first_token",
    "exact_address",
    "same_address_number",
    "name_number",
    "name_length_diff",
    "address_length_diff",
    "name_length_ratio_diff",
    "address_length_ratio_diff",
    # ── New blocking-hit indicators (6) ────────────────────────────────────────
    "block_token2_name",
    "block_name_prefix4_blk",
    "block_sorted_name",
    "block_name_prefix3_addr",
    "block_addr_num_prefix2",
    "block_exact_numeric",
    # ── New similarity features (7) ────────────────────────────────────────────
    "name_token_overlap_count",
    "name_token_jaccard",
    "same_second_token",
    "name_prefix3_match",
    "name_prefix8_match",
    "same_numeric_tokens_str",
    "numeric_token_overlap",
]


def prepare_truth_lookup(con):
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE truth_lookup AS
        SELECT
            source1_entity_id,
            TRIM(u.match_id) AS matched_entity_id
        FROM read_csv(
            ?,
            delim='\t',
            header=true
        )
        CROSS JOIN UNNEST(
            STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')
        ) AS u(match_id)
        WHERE TRIM(u.match_id) <> ''
        """,
        [GROUND_TRUTH.as_posix()],
    )


def make_feature_query_v2(split: str, candidates_path: Path) -> str:
    """Feature query over v2 candidates with 30 features."""

    if split == "valid":
        candidate_filter = "hash(c.source1_entity_id) % 100 = 0"
    else:
        # Training: exclude val (hash%10=0 excludes the 10% containing hash%100=0)
        # Keep all positives in training split; 1-in-100 negatives
        candidate_filter = """
            hash(c.source1_entity_id) % 10 <> 0
            AND
            (
                (
                    t.matched_entity_id IS NOT NULL
                    AND hash(c.source1_entity_id || '|' || c.candidate_entity_id) % 20 = 0
                )
                OR
                (
                    t.matched_entity_id IS NULL
                    AND hash(c.source1_entity_id || '|' || c.candidate_entity_id) % 100 = 0
                )
            )
        """

    return f"""
        SELECT
            c.source1_entity_id,
            c.candidate_entity_id,
            c.candidate_source,

            CASE WHEN t.matched_entity_id IS NOT NULL THEN 1 ELSE 0 END AS label,

            -- Source identity
            CASE WHEN c.candidate_source = 'S2' THEN 0 ELSE 1 END AS candidate_source_code,

            -- Blocking evidence counts
            c.block_count,

            -- Baseline block indicators
            CASE WHEN strpos(c.block_types, 'exact_name')    > 0 THEN 1 ELSE 0 END AS block_exact_name,
            CASE WHEN strpos(c.block_types, 'exact_address') > 0 THEN 1 ELSE 0 END AS block_exact_address,
            CASE WHEN strpos(c.block_types, 'name_number')   > 0 THEN 1 ELSE 0 END AS block_name_number,

            -- New block indicators
            CASE WHEN strpos(c.block_types, 'token2_name')    > 0 THEN 1 ELSE 0 END AS block_token2_name,
            CASE WHEN strpos(c.block_types, 'name_prefix4')   > 0 THEN 1 ELSE 0 END AS block_name_prefix4_blk,
            CASE WHEN strpos(c.block_types, 'sorted_name')    > 0 THEN 1 ELSE 0 END AS block_sorted_name,
            CASE WHEN strpos(c.block_types, 'name_prefix3_addr') > 0 THEN 1 ELSE 0 END AS block_name_prefix3_addr,
            CASE WHEN strpos(c.block_types, 'addr_num_prefix2') > 0 THEN 1 ELSE 0 END AS block_addr_num_prefix2,
            CASE WHEN strpos(c.block_types, 'exact_numeric')  > 0 THEN 1 ELSE 0 END AS block_exact_numeric,

            -- Country
            CASE WHEN s.country_normalized = x.country_normalized THEN 1 ELSE 0 END AS same_country,

            -- Name features
            CASE WHEN s.normalized_name = x.normalized_name AND s.normalized_name <> ''
                 THEN 1 ELSE 0 END AS exact_name,

            CASE WHEN length(s.normalized_name) >= 4 AND length(x.normalized_name) >= 4
                      AND left(s.normalized_name, 4) = left(x.normalized_name, 4)
                 THEN 1 ELSE 0 END AS name_prefix4,

            CASE WHEN length(s.normalized_name) >= 6 AND length(x.normalized_name) >= 6
                      AND left(s.normalized_name, 6) = left(x.normalized_name, 6)
                 THEN 1 ELSE 0 END AS name_prefix6,

            CASE WHEN s.name_first_token = x.name_first_token AND s.name_first_token <> ''
                 THEN 1 ELSE 0 END AS same_first_token,

            -- Address features
            CASE WHEN s.normalized_address = x.normalized_address AND s.normalized_address <> ''
                 THEN 1 ELSE 0 END AS exact_address,

            CASE WHEN s.address_first_number = x.address_first_number AND s.address_first_number <> ''
                 THEN 1 ELSE 0 END AS same_address_number,

            CASE WHEN s.name_first_token = x.name_first_token
                      AND s.address_first_number = x.address_first_number
                      AND s.name_first_token <> '' AND s.address_first_number <> ''
                 THEN 1 ELSE 0 END AS name_number,

            -- Length features
            abs(length(s.normalized_name) - length(x.normalized_name)) AS name_length_diff,
            abs(length(s.normalized_address) - length(x.normalized_address)) AS address_length_diff,

            CAST(abs(length(s.normalized_name) - length(x.normalized_name)) AS DOUBLE)
                / greatest(length(s.normalized_name), length(x.normalized_name), 1)
                AS name_length_ratio_diff,

            CAST(abs(length(s.normalized_address) - length(x.normalized_address)) AS DOUBLE)
                / greatest(length(s.normalized_address), length(x.normalized_address), 1)
                AS address_length_ratio_diff,

            -- ── New similarity features ─────────────────────────────────────────

            -- Token overlap count (integer)
            COALESCE(
                array_length(list_intersect(s.name_tokens, x.name_tokens)), 0
            ) AS name_token_overlap_count,

            -- Jaccard similarity of name token sets
            CAST(
                COALESCE(array_length(list_intersect(s.name_tokens, x.name_tokens)), 0)
                AS DOUBLE
            ) / CAST(
                GREATEST(
                    COALESCE(array_length(list_distinct(list_concat(s.name_tokens, x.name_tokens))), 1), 1
                ) AS DOUBLE
            ) AS name_token_jaccard,

            -- Second name token match
            CASE WHEN array_length(s.name_tokens) >= 2
                      AND array_length(x.name_tokens) >= 2
                      AND s.name_tokens[2] IS NOT NULL
                      AND s.name_tokens[2] = x.name_tokens[2]
                 THEN 1 ELSE 0 END AS same_second_token,

            -- Prefix 3 match
            CASE WHEN length(s.normalized_name) >= 3 AND length(x.normalized_name) >= 3
                      AND left(s.normalized_name, 3) = left(x.normalized_name, 3)
                 THEN 1 ELSE 0 END AS name_prefix3_match,

            -- Prefix 8 match
            CASE WHEN length(s.normalized_name) >= 8 AND length(x.normalized_name) >= 8
                      AND left(s.normalized_name, 8) = left(x.normalized_name, 8)
                 THEN 1 ELSE 0 END AS name_prefix8_match,

            -- All address numeric tokens match (sorted)
            CASE WHEN array_length(s.numeric_tokens) >= 1
                      AND array_length(x.numeric_tokens) >= 1
                      AND array_to_string(list_sort(s.numeric_tokens), '|')
                          = array_to_string(list_sort(x.numeric_tokens), '|')
                 THEN 1 ELSE 0 END AS same_numeric_tokens_str,

            -- Count of matching numeric tokens
            COALESCE(
                array_length(list_intersect(s.numeric_tokens, x.numeric_tokens)), 0
            ) AS numeric_token_overlap

        FROM read_parquet('{candidates_path.as_posix()}') c

        LEFT JOIN truth_lookup t
            ON c.source1_entity_id = t.source1_entity_id
           AND c.candidate_entity_id = t.matched_entity_id

        INNER JOIN read_parquet('{S1.as_posix()}') s
            ON c.source1_entity_id = s.entity_id

        INNER JOIN (
            SELECT entity_id, country_normalized, normalized_name, normalized_address,
                   name_first_token, address_first_number, name_tokens, numeric_tokens
            FROM read_parquet('{S2.as_posix()}')
            UNION ALL
            SELECT entity_id, country_normalized, normalized_name, normalized_address,
                   name_first_token, address_first_number, name_tokens, numeric_tokens
            FROM read_parquet('{S3.as_posix()}')
        ) x ON c.candidate_entity_id = x.entity_id

        WHERE {candidate_filter}
    """


def compute_macro_f05(all_validation_s1, truth_counts, pred_counts, tp_counts):
    """Per-entity macro F0.5, including zero-candidate entities."""
    scores = []
    for source1_id in all_validation_s1:
        true_count = int(truth_counts.get(source1_id, 0))
        pred_count = int(pred_counts.get(source1_id, 0))
        tp = int(tp_counts.get(source1_id, 0))

        if true_count == 0 and pred_count == 0:
            f05 = 1.0
        elif pred_count == 0 or true_count == 0:
            f05 = 0.0
        else:
            precision = tp / pred_count
            recall = tp / true_count
            if precision == 0.0 and recall == 0.0:
                f05 = 0.0
            else:
                f05 = (1.25 * precision * recall) / (0.25 * precision + recall)
        scores.append(f05)

    return float(np.mean(scores)) if scores else 0.0


def main():
    t0 = time.time()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not CANDIDATES_V2.exists():
        raise FileNotFoundError(
            f"v2 candidates not found: {CANDIDATES_V2}\n"
            "Run: python src/blocking_v2.py --split train"
        )

    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("PRAGMA threads=2")
    con.execute(f"PRAGMA memory_limit='{os.environ.get('DUCKDB_MEMORY_LIMIT', '14GB')}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(f"PRAGMA temp_directory='{temp_dir.as_posix()}'")
    con.execute("PRAGMA max_temp_directory_size='50GB'")

    prepare_truth_lookup(con)

    # =========================================================
    # TRAINING DATA
    # =========================================================
    print("=" * 90)
    print("STEP 1/4 - CREATING TRAINING DATA (v2 candidates)")
    print("=" * 90)

    train_query = make_feature_query_v2("train", CANDIDATES_V2)
    train_table = con.execute(f"SELECT * FROM ({train_query}) q").fetchnumpy()
    n_train = len(train_table["label"])
    pos_train = int(train_table["label"].sum())
    neg_train = n_train - pos_train
    print(f"Training rows: {n_train:,}  (pos={pos_train:,}, neg={neg_train:,})")

    # =========================================================
    # VALIDATION DATA
    # =========================================================
    print("\n" + "=" * 90)
    print("STEP 2/4 - CREATING VALIDATION DATA (v2 candidates, same 22,016 S1 entities)")
    print("=" * 90)

    valid_query = make_feature_query_v2("valid", CANDIDATES_V2)
    valid_table = con.execute(f"SELECT * FROM ({valid_query}) q").fetchnumpy()
    n_valid = len(valid_table["label"])
    pos_valid = int(valid_table["label"].sum())
    print(f"Validation rows: {n_valid:,}  (pos={pos_valid:,})")

    # =========================================================
    # BUILD NUMPY ARRAYS
    # =========================================================
    print("\n" + "=" * 90)
    print("STEP 3/4 - TRAINING LIGHTGBM V2")
    print("=" * 90)

    feature_columns = FEATURE_COLUMNS_V2
    missing_train = [c for c in feature_columns if c not in train_table]
    missing_valid = [c for c in feature_columns if c not in valid_table]
    if missing_train or missing_valid:
        raise RuntimeError(
            f"Feature schema mismatch. Missing train: {missing_train}; "
            f"missing valid: {missing_valid}"
        )

    print(f"Features: {len(feature_columns)}")
    print(feature_columns)

    X_train = np.empty((n_train, len(feature_columns)), dtype=np.float32)
    for j, c in enumerate(feature_columns):
        X_train[:, j] = train_table[c].astype(np.float32)
    y_train = train_table["label"].astype(np.int8)

    X_valid = np.empty((n_valid, len(feature_columns)), dtype=np.float32)
    for j, c in enumerate(feature_columns):
        X_valid[:, j] = valid_table[c].astype(np.float32)
    y_valid = valid_table["label"].astype(np.int8)

    # Class imbalance ratio for scale_pos_weight
    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(len(y_train) - n_pos, 1)
    spw = n_neg / n_pos
    print(f"scale_pos_weight: {spw:.2f}")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        scale_pos_weight=min(spw, 5.0),  # cap to avoid over-precision
        random_state=42,
        n_jobs=2,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(50, verbose=True)],
    )

    model.booster_.save_model(MODEL_FILE.as_posix())
    print(f"\nModel saved: {MODEL_FILE}")
    print(f"Best iteration: {model.best_iteration_}")

    # =========================================================
    # VALIDATION SWEEP
    # =========================================================
    print("\n" + "=" * 90)
    print("STEP 4/4 - THRESHOLD SWEEP (macro F0.5)")
    print("=" * 90)

    valid_scores = model.predict_proba(X_valid)[:, 1]

    # Ground-truth counts for validation S1 entities
    validation_truth = con.execute(
        """
        SELECT source1_entity_id, COUNT(*) AS true_count
        FROM (
            SELECT source1_entity_id, TRIM(u.match_id) AS matched_entity_id
            FROM read_csv(?, delim='\t', header=true)
            CROSS JOIN UNNEST(
                STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')
            ) AS u(match_id)
            WHERE TRIM(u.match_id) <> ''
              AND hash(source1_entity_id) % 100 = 0
        )
        GROUP BY source1_entity_id
        """,
        [GROUND_TRUTH.as_posix()],
    ).fetchall()
    truth_counts = {sid: int(tc) for sid, tc in validation_truth}

    # All 22,016 validation S1 entities (including zero-candidate)
    all_validation_s1 = [
        row[0]
        for row in con.execute(
            f"""
            SELECT DISTINCT entity_id
            FROM read_parquet('{S1.as_posix()}')
            WHERE hash(entity_id) % 100 = 0
            ORDER BY entity_id
            """
        ).fetchall()
    ]

    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    best_score = -1.0
    best_threshold = None
    sweep_results = []

    for threshold in thresholds:
        pred_counts: dict = {}
        tp_counts: dict = {}
        for source1_id, score, label in zip(
            valid_table["source1_entity_id"], valid_scores, valid_table["label"]
        ):
            if score < threshold:
                continue
            pred_counts[source1_id] = pred_counts.get(source1_id, 0) + 1
            if int(label) == 1:
                tp_counts[source1_id] = tp_counts.get(source1_id, 0) + 1

        macro_f05 = compute_macro_f05(all_validation_s1, truth_counts, pred_counts, tp_counts)
        total_pred = sum(pred_counts.values())
        total_tp = sum(tp_counts.values())
        micro_prec = total_tp / max(total_pred, 1)
        total_true = sum(truth_counts.values())
        micro_rec = total_tp / max(total_true, 1)

        print(
            f"  threshold={threshold:.2f}  macro_F0.5={macro_f05:.6f}  "
            f"prec={micro_prec:.4f}  rec={micro_rec:.4f}  "
            f"pred={total_pred:,}  tp={total_tp:,}"
        )

        sweep_results.append({
            "threshold": threshold,
            "macro_f05": macro_f05,
            "micro_precision": micro_prec,
            "micro_recall": micro_rec,
            "predicted_pairs": total_pred,
            "true_positives": total_tp,
        })

        if macro_f05 > best_score:
            best_score = macro_f05
            best_threshold = threshold

    elapsed = time.time() - t0
    print("\n" + "=" * 90)
    print("V2 RESULT")
    print("=" * 90)
    print(f"Best threshold:      {best_threshold:.2f}")
    print(f"Validation macro F0.5: {best_score:.6f}")
    print(f"Baseline macro F0.5:   0.564513  (3-rule baseline @ threshold=0.25)")
    print(f"Runtime:             {elapsed:.0f}s")

    # Candidate recall on validation
    n_gt = sum(truth_counts.values())
    val_cands = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet('{CANDIDATES_V2.as_posix()}')
        WHERE hash(source1_entity_id) % 100 = 0
        """
    ).fetchone()[0]
    gt_in_cands = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet('{CANDIDATES_V2.as_posix()}') c
        INNER JOIN truth_lookup t
            ON c.source1_entity_id = t.source1_entity_id
           AND c.candidate_entity_id = t.matched_entity_id
        WHERE hash(c.source1_entity_id) % 100 = 0
        """
    ).fetchone()[0]
    cand_recall = 100.0 * gt_in_cands / max(n_gt, 1)
    print(f"Candidate recall:    {cand_recall:.2f}%  ({gt_in_cands:,}/{n_gt:,})")
    print(f"Val candidate pairs: {val_cands:,}")

    # Save threshold metadata
    metadata = {
        "threshold": best_threshold,
        "validation_macro_f05": best_score,
        "baseline_macro_f05": 0.5645125318655821,
        "validation_split": "hash(source1_entity_id) % 100 = 0",
        "validation_s1_entities": len(all_validation_s1),
        "candidate_recall_pct": cand_recall,
        "n_estimators_best": model.best_iteration_,
        "feature_columns": feature_columns,
        "sweep_results": sweep_results,
        "elapsed_seconds": elapsed,
    }
    THRESHOLD_FILE.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Threshold metadata saved: {THRESHOLD_FILE}")

    train_table = None
    valid_table = None
    X_train = None
    X_valid = None
    gc.collect()


if __name__ == "__main__":
    main()
