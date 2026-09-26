from pathlib import Path
import gc
import json
import os

import duckdb
import numpy as np
import lightgbm as lgb


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("DATASET_DIR", ROOT / "dataset"))

CANDIDATES = ROOT / "data_processed" / "train_candidate_pairs.parquet"
GROUND_TRUTH = DATASET_DIR / "train" / "train_ground_truth.tsv"

S1 = ROOT / "data_processed" / "train_source1.parquet"
S2 = ROOT / "data_processed" / "train_source2.parquet"
S3 = ROOT / "data_processed" / "train_source3.parquet"

OUTPUT_DIR = ROOT / "data_processed"
MODEL_DIR = ROOT / "models"

TRAIN_FILE = OUTPUT_DIR / "baseline_train.parquet"
VALID_FILE = OUTPUT_DIR / "baseline_valid.parquet"
MODEL_FILE = MODEL_DIR / "baseline_lgbm.txt"
THRESHOLD_FILE = MODEL_DIR / "baseline_threshold.json"

FEATURE_COLUMNS = [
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
]


def prepare_truth_lookup(con: duckdb.DuckDBPyConnection) -> None:
    """Pre-normalize ground-truth matches to avoid an OOM-prone string split per row."""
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
            STRING_SPLIT(
                COALESCE(matched_entity_ids, ''),
                ','
            )
        ) AS u(match_id)
        WHERE TRIM(u.match_id) <> ''
        """,
        [GROUND_TRUTH.as_posix()],
    )


def make_feature_query(split: str) -> str:
    """
    Creates labeled candidate pairs with cheap baseline features.

    Validation:
        10% of Source-1 entities held out by hash.

    Training:
        Remaining 90%, with deterministic sampling of positives
        and negatives to keep the first model manageable.
    """

    if split == "valid":
        candidate_filter = """
            hash(c.source1_entity_id) % 100 = 0
        """

    else:
        candidate_filter = """
            hash(c.source1_entity_id) % 10 <> 0
            AND
            (
                (
                    t.matched_entity_id IS NOT NULL
                    AND
                    hash(
                        c.source1_entity_id || '|' ||
                        c.candidate_entity_id
                    ) % 50 = 0
                )
                OR
                (
                    t.matched_entity_id IS NULL
                    AND
                    hash(
                        c.source1_entity_id || '|' ||
                        c.candidate_entity_id
                    ) % 100 = 0
                )
            )
        """

    return f"""
        SELECT

            c.source1_entity_id,
            c.candidate_entity_id,
            c.candidate_source,

            CASE
                WHEN t.matched_entity_id IS NOT NULL
                THEN 1
                ELSE 0
            END AS label,

            -- Source identity
            CASE
                WHEN c.candidate_source = 'S2'
                THEN 0
                ELSE 1
            END AS candidate_source_code,

            -- Blocking evidence
            c.block_count,

            CASE
                WHEN strpos(c.block_types, 'exact_name') > 0
                THEN 1 ELSE 0
            END AS block_exact_name,

            CASE
                WHEN strpos(c.block_types, 'exact_address') > 0
                THEN 1 ELSE 0
            END AS block_exact_address,

            CASE
                WHEN strpos(c.block_types, 'name_number') > 0
                THEN 1 ELSE 0
            END AS block_name_number,

            -- Country
            CASE
                WHEN s.country_normalized =
                     x.country_normalized
                THEN 1 ELSE 0
            END AS same_country,

            -- Name evidence
            CASE
                WHEN s.normalized_name =
                     x.normalized_name
                     AND s.normalized_name <> ''
                THEN 1 ELSE 0
            END AS exact_name,

            CASE
                WHEN length(s.normalized_name) >= 4
                     AND length(x.normalized_name) >= 4
                     AND left(s.normalized_name, 4) =
                         left(x.normalized_name, 4)
                THEN 1 ELSE 0
            END AS name_prefix4,

            CASE
                WHEN length(s.normalized_name) >= 6
                     AND length(x.normalized_name) >= 6
                     AND left(s.normalized_name, 6) =
                         left(x.normalized_name, 6)
                THEN 1 ELSE 0
            END AS name_prefix6,

            CASE
                WHEN s.name_first_token =
                     x.name_first_token
                     AND s.name_first_token <> ''
                THEN 1 ELSE 0
            END AS same_first_token,

            -- Address evidence
            CASE
                WHEN s.normalized_address =
                     x.normalized_address
                     AND s.normalized_address <> ''
                THEN 1 ELSE 0
            END AS exact_address,

            CASE
                WHEN s.address_first_number =
                     x.address_first_number
                     AND s.address_first_number <> ''
                THEN 1 ELSE 0
            END AS same_address_number,

            CASE
                WHEN s.name_first_token =
                     x.name_first_token
                     AND s.address_first_number =
                         x.address_first_number
                     AND s.name_first_token <> ''
                     AND s.address_first_number <> ''
                THEN 1 ELSE 0
            END AS name_number,

            -- Length relationships
            abs(
                length(s.normalized_name) -
                length(x.normalized_name)
            ) AS name_length_diff,

            abs(
                length(s.normalized_address) -
                length(x.normalized_address)
            ) AS address_length_diff,

            -- Relative name length
            CAST(
                abs(
                    length(s.normalized_name) -
                    length(x.normalized_name)
                ) AS DOUBLE
            )
            /
            greatest(
                length(s.normalized_name),
                length(x.normalized_name),
                1
            ) AS name_length_ratio_diff,

            -- Relative address length
            CAST(
                abs(
                    length(s.normalized_address) -
                    length(x.normalized_address)
                ) AS DOUBLE
            )
            /
            greatest(
                length(s.normalized_address),
                length(x.normalized_address),
                1
            ) AS address_length_ratio_diff

        FROM read_parquet(
            '{CANDIDATES.as_posix()}'
        ) c

        LEFT JOIN truth_lookup t
            ON c.source1_entity_id =
               t.source1_entity_id
           AND c.candidate_entity_id =
               t.matched_entity_id

        INNER JOIN read_parquet(
            '{S1.as_posix()}'
        ) s
            ON c.source1_entity_id =
               s.entity_id

        INNER JOIN
        (
            SELECT
                entity_id,
                country_normalized,
                normalized_name,
                normalized_address,
                name_first_token,
                address_first_number
            FROM read_parquet('{S2.as_posix()}')

            UNION ALL

            SELECT
                entity_id,
                country_normalized,
                normalized_name,
                normalized_address,
                name_first_token,
                address_first_number
            FROM read_parquet('{S3.as_posix()}')
        ) x
            ON c.candidate_entity_id =
               x.entity_id

        WHERE
            {candidate_filter}
    """


def load_feature_table(con, parquet_path: Path):
    """Load a Parquet feature table into a dict of NumPy arrays.

    This keeps the pipeline compatible with the project environment while avoiding
    an unnecessary pandas dependency and memory-heavy DataFrame conversion.
    """
    rows = con.execute(
        f"SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
    ).fetchnumpy()
    return {key: np.asarray(value) for key, value in rows.items()}


def compute_macro_f05(all_validation_s1, truth_counts, pred_counts, tp_counts):
    """Compute per-entity macro F0.5, including singleton entities with zero candidates."""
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    con.execute("PRAGMA threads=2")
    con.execute(
        f"PRAGMA memory_limit='{os.environ.get('DUCKDB_MEMORY_LIMIT', '16GB')}'"
    )
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(
        f"PRAGMA temp_directory='{temp_dir.as_posix()}'"
    )
    con.execute(
        "PRAGMA max_temp_directory_size='50GB'"
    )

    prepare_truth_lookup(con)

    # =========================================================
    # CREATE TRAINING DATA
    # =========================================================

    print("=" * 90)
    print("STEP 1/4 - CREATING BASELINE TRAINING DATA")
    print("=" * 90)

    train_query = make_feature_query("train")
    train_table = con.execute(f"SELECT * FROM ({train_query}) q").fetchnumpy()
    print(f"Training rows: {len(train_table['label']):,}")

    # =========================================================
    # CREATE VALIDATION DATA
    # =========================================================

    print("\n" + "=" * 90)
    print("STEP 2/4 - CREATING VALIDATION DATA")
    print("=" * 90)

    valid_query = make_feature_query("valid")
    valid_table = con.execute(f"SELECT * FROM ({valid_query}) q").fetchnumpy()
    print(f"Validation rows: {len(valid_table['label']):,}")

    # =========================================================
    # LOAD TRAINING DATA
    # =========================================================

    print("\n" + "=" * 90)
    print("STEP 3/4 - TRAINING LIGHTGBM")
    print("=" * 90)

    id_columns = [
        "source1_entity_id",
        "candidate_entity_id",
        "candidate_source",
    ]

    feature_columns = FEATURE_COLUMNS
    missing_train_features = [
        column for column in feature_columns if column not in train_table
    ]
    missing_valid_features = [
        column for column in feature_columns if column not in valid_table
    ]
    if missing_train_features or missing_valid_features:
        raise RuntimeError(
            "Feature schema mismatch. Missing training features: "
            f"{missing_train_features}; missing validation features: "
            f"{missing_valid_features}"
        )

    print(f"Features: {len(feature_columns)}")
    print(feature_columns)

    n_train = len(train_table["label"])
    n_valid = len(valid_table["label"])

    X_train = np.empty((n_train, len(feature_columns)), dtype=np.float32)
    for j, c in enumerate(feature_columns):
        X_train[:, j] = train_table[c].astype(np.float32)
    y_train = train_table["label"].astype(np.int8)

    X_valid = np.empty((n_valid, len(feature_columns)), dtype=np.float32)
    for j, c in enumerate(feature_columns):
        X_valid[:, j] = valid_table[c].astype(np.float32)
    y_valid = valid_table["label"].astype(np.int8)

    positive = int(y_train.sum())
    negative = len(y_train) - positive

    print(f"Positive training pairs: {positive:,}")
    print(f"Negative training pairs: {negative:,}")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=200,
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

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_valid, y_valid)
        ],
        callbacks=[
            lgb.early_stopping(
                40,
                verbose=True
            )
        ],
    )

    model.booster_.save_model(
        MODEL_FILE.as_posix()
    )

    print(f"\nModel saved: {MODEL_FILE}")

    # =========================================================
    # VALIDATION PREDICTIONS
    # =========================================================

    print("\n" + "=" * 90)
    print("STEP 4/4 - VALIDATION F0.5")
    print("=" * 90)

    valid_scores = model.predict_proba(X_valid)[:, 1]

    validation_truth = con.execute("""
        SELECT
            source1_entity_id,
            COUNT(*) AS true_count
        FROM
        (
            SELECT
                source1_entity_id,
                TRIM(u.match_id) AS matched_entity_id
            FROM read_csv(
                ?,
                delim='\t',
                header=true
            )
            CROSS JOIN UNNEST(
                STRING_SPLIT(
                    COALESCE(matched_entity_ids, ''),
                    ','
                )
            ) AS u(match_id)
            WHERE TRIM(u.match_id) <> ''
              AND hash(source1_entity_id) % 100 = 0
        )
        GROUP BY source1_entity_id
    """, [GROUND_TRUTH.as_posix()]).fetchall()

    truth_counts = {
        source1_id: int(true_count)
        for source1_id, true_count in validation_truth
    }

    validation_entities = con.execute(
        f"""
        SELECT DISTINCT entity_id
        FROM read_parquet('{S1.as_posix()}')
        WHERE hash(entity_id) % 100 = 0
        ORDER BY entity_id
        """
    ).fetchall()
    all_validation_s1 = [row[0] for row in validation_entities]

    thresholds = [
        0.50,
        0.60,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
    ]

    best_score = -1.0
    best_threshold = None

    for threshold in thresholds:
        pred_counts = {}
        tp_counts = {}

        for source1_id, score, label in zip(
            valid_table["source1_entity_id"],
            valid_scores,
            valid_table["label"],
        ):
            if score < threshold:
                continue

            pred_counts[source1_id] = pred_counts.get(source1_id, 0) + 1
            if int(label) == 1:
                tp_counts[source1_id] = tp_counts.get(source1_id, 0) + 1

        macro_f05 = compute_macro_f05(
            all_validation_s1,
            truth_counts,
            pred_counts,
            tp_counts,
        )

        print(
            f"threshold={threshold:.2f} "
            f"macro_F0.5={macro_f05:.6f}"
        )

        if macro_f05 > best_score:
            best_score = macro_f05
            best_threshold = threshold

    print("\n" + "=" * 90)
    print("BASELINE RESULT")
    print("=" * 90)
    print(
        f"Best threshold: {best_threshold:.2f}"
    )
    print(
        f"Validation macro F0.5: {best_score:.6f}"
    )

    THRESHOLD_FILE.write_text(
        json.dumps(
            {
                "threshold": best_threshold,
                "validation_macro_f05": best_score,
                "validation_split": "hash(source1_entity_id) % 100 = 0",
                "feature_columns": feature_columns,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Threshold metadata saved: {THRESHOLD_FILE}")

    train_table = None
    valid_table = None
    X_train = None
    X_valid = None

    gc.collect()


if __name__ == "__main__":
    main()