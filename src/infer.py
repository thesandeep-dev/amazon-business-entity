from pathlib import Path
import argparse
import json
import os

import duckdb
import lightgbm as lgb
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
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


def sql_feature_query(candidates: Path, source1: Path, source2: Path, source3: Path) -> str:
    return f"""
        SELECT
            c.source1_entity_id,
            c.candidate_entity_id,
            CASE WHEN c.candidate_source = 'S2' THEN 0 ELSE 1 END AS candidate_source_code,
            c.block_count,
            CASE WHEN strpos(c.block_types, 'exact_name') > 0 THEN 1 ELSE 0 END AS block_exact_name,
            CASE WHEN strpos(c.block_types, 'exact_address') > 0 THEN 1 ELSE 0 END AS block_exact_address,
            CASE WHEN strpos(c.block_types, 'name_number') > 0 THEN 1 ELSE 0 END AS block_name_number,
            CASE WHEN s.country_normalized = x.country_normalized THEN 1 ELSE 0 END AS same_country,
            CASE WHEN s.normalized_name = x.normalized_name AND s.normalized_name <> '' THEN 1 ELSE 0 END AS exact_name,
            CASE WHEN length(s.normalized_name) >= 4 AND length(x.normalized_name) >= 4
                 AND left(s.normalized_name, 4) = left(x.normalized_name, 4) THEN 1 ELSE 0 END AS name_prefix4,
            CASE WHEN length(s.normalized_name) >= 6 AND length(x.normalized_name) >= 6
                 AND left(s.normalized_name, 6) = left(x.normalized_name, 6) THEN 1 ELSE 0 END AS name_prefix6,
            CASE WHEN s.name_first_token = x.name_first_token AND s.name_first_token <> '' THEN 1 ELSE 0 END AS same_first_token,
            CASE WHEN s.normalized_address = x.normalized_address AND s.normalized_address <> '' THEN 1 ELSE 0 END AS exact_address,
            CASE WHEN s.address_first_number = x.address_first_number AND s.address_first_number <> '' THEN 1 ELSE 0 END AS same_address_number,
            CASE WHEN s.name_first_token = x.name_first_token
                      AND s.address_first_number = x.address_first_number
                      AND s.name_first_token <> '' AND s.address_first_number <> ''
                 THEN 1 ELSE 0 END AS name_number,
            abs(length(s.normalized_name) - length(x.normalized_name)) AS name_length_diff,
            abs(length(s.normalized_address) - length(x.normalized_address)) AS address_length_diff,
            CAST(abs(length(s.normalized_name) - length(x.normalized_name)) AS DOUBLE)
                / greatest(length(s.normalized_name), length(x.normalized_name), 1) AS name_length_ratio_diff,
            CAST(abs(length(s.normalized_address) - length(x.normalized_address)) AS DOUBLE)
                / greatest(length(s.normalized_address), length(x.normalized_address), 1) AS address_length_ratio_diff
        FROM read_parquet('{candidates.as_posix()}') c
        INNER JOIN read_parquet('{source1.as_posix()}') s
            ON c.source1_entity_id = s.entity_id
        INNER JOIN (
            SELECT entity_id, country_normalized, normalized_name, normalized_address,
                   name_first_token, address_first_number
            FROM read_parquet('{source2.as_posix()}')
            UNION ALL
            SELECT entity_id, country_normalized, normalized_name, normalized_address,
                   name_first_token, address_first_number
            FROM read_parquet('{source3.as_posix()}')
        ) x ON c.candidate_entity_id = x.entity_id
    """


def configure_connection() -> duckdb.DuckDBPyConnection:
    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=2")
    con.execute(
        f"PRAGMA memory_limit='{os.environ.get('DUCKDB_MEMORY_LIMIT', '8GB')}'"
    )
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(f"PRAGMA temp_directory='{temp_dir.as_posix()}'")
    con.execute("PRAGMA max_temp_directory_size='30GB'")
    return con


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Inference requires prepared Parquet files and a trained model. "
            "Missing: " + ", ".join(missing)
        )


def write_candidate_output(con, candidates: Path, source1: Path, output: Path) -> None:
    con.execute(
        f"""
        COPY (
            SELECT s.entity_id AS source1_entity_id,
                   COALESCE(string_agg(CAST(c.candidate_entity_id AS VARCHAR), ','
                                       ORDER BY c.candidate_entity_id), '') AS candidate_entity_ids
            FROM read_parquet('{source1.as_posix()}') s
            LEFT JOIN read_parquet('{candidates.as_posix()}') c
              ON s.entity_id = c.source1_entity_id
            GROUP BY s.entity_id
            ORDER BY s.entity_id
        ) TO '{output.as_posix()}' (FORMAT CSV, HEADER, DELIMITER '\t', QUOTE '"')
        """
    )


def write_matching_output(con, source1: Path, positive_pairs: Path, output: Path) -> None:
    con.execute(
        f"""
        COPY (
            WITH predicted AS (
                SELECT source1_entity_id,
                       string_agg(candidate_entity_id, ',' ORDER BY candidate_entity_id) AS matched_entity_ids
                FROM read_csv('{positive_pairs.as_posix()}', delim='\t', header=true,
                              columns={{'source1_entity_id': 'VARCHAR', 'candidate_entity_id': 'VARCHAR'}})
                WHERE candidate_entity_id <> ''
                GROUP BY source1_entity_id
            )
            SELECT s.entity_id AS source1_entity_id,
                   COALESCE(p.matched_entity_ids, '') AS matched_entity_ids
            FROM read_parquet('{source1.as_posix()}') s
            LEFT JOIN predicted p ON s.entity_id = p.source1_entity_id
            ORDER BY s.entity_id
        ) TO '{output.as_posix()}' (FORMAT CSV, HEADER, DELIMITER '\t', QUOTE '"')
        """
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score test blocking candidates and write submission TSVs.")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data_processed")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "baseline_lgbm.txt")
    parser.add_argument("--threshold", type=Path, default=ROOT / "models" / "baseline_threshold.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submission" / "output")
    parser.add_argument("--batch-size", type=int, default=100000)
    args = parser.parse_args()

    processed = args.processed_dir
    candidates = processed / "test_candidate_pairs.parquet"
    source1 = processed / "test_source1.parquet"
    source2 = processed / "test_source2.parquet"
    source3 = processed / "test_source3.parquet"
    require_files([candidates, source1, source2, source3, args.model, args.threshold])

    threshold_metadata = json.loads(args.threshold.read_text(encoding="utf-8"))
    threshold = threshold_metadata.get("threshold")
    saved_features = threshold_metadata.get("feature_columns")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise RuntimeError(f"Invalid persisted threshold in {args.threshold}: {threshold!r}")
    if saved_features != FEATURE_COLUMNS:
        raise RuntimeError("Persisted threshold feature schema does not match inference schema")

    model = lgb.Booster(model_file=args.model.as_posix())
    if model.num_feature() != len(FEATURE_COLUMNS):
        raise RuntimeError(
            f"Model has {model.num_feature()} features; expected {len(FEATURE_COLUMNS)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    positive_pairs = args.output_dir / ".inference_positive_pairs.tsv"
    con = configure_connection()
    try:
        with positive_pairs.open("w", encoding="utf-8", newline="") as positive_file:
            positive_file.write("source1_entity_id\tcandidate_entity_id\n")
            reader = con.execute(
                sql_feature_query(candidates, source1, source2, source3)
            ).to_arrow_reader(batch_size=args.batch_size)
            total = 0
            predicted = 0
            for batch in reader:
                names = batch.schema.names
                columns = {name: batch.column(names.index(name)) for name in names}
                features = np.column_stack([
                    np.asarray(columns[name].to_numpy(zero_copy_only=False), dtype=np.float32)
                    for name in FEATURE_COLUMNS
                ])
                scores = model.predict(features)
                source1_ids = columns["source1_entity_id"].to_pylist()
                candidate_ids = columns["candidate_entity_id"].to_pylist()
                for source1_id, candidate_id, score in zip(source1_ids, candidate_ids, scores):
                    total += 1
                    if float(score) >= threshold:
                        positive_file.write(f"{source1_id}\t{candidate_id}\n")
                        predicted += 1
        write_candidate_output(con, candidates, source1, args.output_dir / "candidate_pairs.tsv")
        write_matching_output(con, source1, positive_pairs, args.output_dir / "matching_results.tsv")
    finally:
        con.close()
        if positive_pairs.exists():
            positive_pairs.unlink()

    print(f"Scored candidate pairs: {total:,}")
    print(f"Predicted matches: {predicted:,}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Candidate output: {args.output_dir / 'candidate_pairs.tsv'}")
    print(f"Matching output: {args.output_dir / 'matching_results.tsv'}")


if __name__ == "__main__":
    main()