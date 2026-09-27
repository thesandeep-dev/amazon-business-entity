"""
infer_v2.py  –  Score v2 test candidates with v2 model; write submission TSVs.

Reads:  data_processed/test_candidate_pairs_v2.parquet
        models/v2_lgbm.txt
        models/v2_threshold.json
Writes: submission_v2/output/matching_results.tsv
        submission_v2/output/candidate_pairs.tsv

Does NOT touch submission/output/ or any baseline artifacts.
"""
from pathlib import Path
import json
import os
import time

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS_V2 = [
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
    "block_token2_name",
    "block_name_prefix4_blk",
    "block_sorted_name",
    "block_name_prefix3_addr",
    "block_addr_num_prefix2",
    "block_exact_numeric",
    "name_token_overlap_count",
    "name_token_jaccard",
    "same_second_token",
    "name_prefix3_match",
    "name_prefix8_match",
    "same_numeric_tokens_str",
    "numeric_token_overlap",
]


def sql_feature_query_v2(candidates: Path, source1: Path, source2: Path, source3: Path) -> str:
    return f"""
        SELECT
            c.source1_entity_id,
            c.candidate_entity_id,
            CASE WHEN c.candidate_source = 'S2' THEN 0 ELSE 1 END AS candidate_source_code,
            c.block_count,
            CASE WHEN strpos(c.block_types, 'exact_name')    > 0 THEN 1 ELSE 0 END AS block_exact_name,
            CASE WHEN strpos(c.block_types, 'exact_address') > 0 THEN 1 ELSE 0 END AS block_exact_address,
            CASE WHEN strpos(c.block_types, 'name_number')   > 0 THEN 1 ELSE 0 END AS block_name_number,
            CASE WHEN strpos(c.block_types, 'token2_name')    > 0 THEN 1 ELSE 0 END AS block_token2_name,
            CASE WHEN strpos(c.block_types, 'name_prefix4')   > 0 THEN 1 ELSE 0 END AS block_name_prefix4_blk,
            CASE WHEN strpos(c.block_types, 'sorted_name')    > 0 THEN 1 ELSE 0 END AS block_sorted_name,
            CASE WHEN strpos(c.block_types, 'name_prefix3_addr') > 0 THEN 1 ELSE 0 END AS block_name_prefix3_addr,
            CASE WHEN strpos(c.block_types, 'addr_num_prefix2') > 0 THEN 1 ELSE 0 END AS block_addr_num_prefix2,
            CASE WHEN strpos(c.block_types, 'exact_numeric')  > 0 THEN 1 ELSE 0 END AS block_exact_numeric,
            CASE WHEN s.country_normalized = x.country_normalized THEN 1 ELSE 0 END AS same_country,
            CASE WHEN s.normalized_name = x.normalized_name AND s.normalized_name <> '' THEN 1 ELSE 0 END AS exact_name,
            CASE WHEN length(s.normalized_name) >= 4 AND length(x.normalized_name) >= 4
                      AND left(s.normalized_name, 4) = left(x.normalized_name, 4)
                 THEN 1 ELSE 0 END AS name_prefix4,
            CASE WHEN length(s.normalized_name) >= 6 AND length(x.normalized_name) >= 6
                      AND left(s.normalized_name, 6) = left(x.normalized_name, 6)
                 THEN 1 ELSE 0 END AS name_prefix6,
            CASE WHEN s.name_first_token = x.name_first_token AND s.name_first_token <> '' THEN 1 ELSE 0 END AS same_first_token,
            CASE WHEN s.normalized_address = x.normalized_address AND s.normalized_address <> '' THEN 1 ELSE 0 END AS exact_address,
            CASE WHEN s.address_first_number = x.address_first_number AND s.address_first_number <> '' THEN 1 ELSE 0 END AS same_address_number,
            CASE WHEN s.name_first_token = x.name_first_token
                      AND s.address_first_number = x.address_first_number
                      AND s.name_first_token <> '' AND s.address_first_number <> ''
                 THEN 1 ELSE 0 END AS name_number,
            abs(length(s.normalized_name)    - length(x.normalized_name))    AS name_length_diff,
            abs(length(s.normalized_address) - length(x.normalized_address)) AS address_length_diff,
            CAST(abs(length(s.normalized_name) - length(x.normalized_name)) AS DOUBLE)
                / greatest(length(s.normalized_name), length(x.normalized_name), 1) AS name_length_ratio_diff,
            CAST(abs(length(s.normalized_address) - length(x.normalized_address)) AS DOUBLE)
                / greatest(length(s.normalized_address), length(x.normalized_address), 1) AS address_length_ratio_diff,
            COALESCE(array_length(list_intersect(s.name_tokens, x.name_tokens)), 0) AS name_token_overlap_count,
            CAST(COALESCE(array_length(list_intersect(s.name_tokens, x.name_tokens)), 0) AS DOUBLE)
                / CAST(GREATEST(COALESCE(array_length(list_distinct(list_concat(s.name_tokens, x.name_tokens))), 1), 1) AS DOUBLE) AS name_token_jaccard,
            CASE WHEN array_length(s.name_tokens) >= 2 AND array_length(x.name_tokens) >= 2
                      AND s.name_tokens[2] IS NOT NULL AND s.name_tokens[2] = x.name_tokens[2]
                 THEN 1 ELSE 0 END AS same_second_token,
            CASE WHEN length(s.normalized_name) >= 3 AND length(x.normalized_name) >= 3
                      AND left(s.normalized_name, 3) = left(x.normalized_name, 3)
                 THEN 1 ELSE 0 END AS name_prefix3_match,
            CASE WHEN length(s.normalized_name) >= 8 AND length(x.normalized_name) >= 8
                      AND left(s.normalized_name, 8) = left(x.normalized_name, 8)
                 THEN 1 ELSE 0 END AS name_prefix8_match,
            CASE WHEN array_length(s.numeric_tokens) >= 1 AND array_length(x.numeric_tokens) >= 1
                      AND array_to_string(list_sort(s.numeric_tokens), '|')
                          = array_to_string(list_sort(x.numeric_tokens), '|')
                 THEN 1 ELSE 0 END AS same_numeric_tokens_str,
            COALESCE(array_length(list_intersect(s.numeric_tokens, x.numeric_tokens)), 0) AS numeric_token_overlap
        FROM read_parquet('{candidates.as_posix()}') c
        INNER JOIN read_parquet('{source1.as_posix()}') s ON c.source1_entity_id = s.entity_id
        INNER JOIN (
            SELECT entity_id, country_normalized, normalized_name, normalized_address,
                   name_first_token, address_first_number, name_tokens, numeric_tokens
            FROM read_parquet('{source2.as_posix()}')
            UNION ALL
            SELECT entity_id, country_normalized, normalized_name, normalized_address,
                   name_first_token, address_first_number, name_tokens, numeric_tokens
            FROM read_parquet('{source3.as_posix()}')
        ) x ON c.candidate_entity_id = x.entity_id
    """


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data_processed")
    parser.add_argument("--model",     type=Path, default=ROOT / "models" / "v2_lgbm.txt")
    parser.add_argument("--threshold", type=Path, default=ROOT / "models" / "v2_threshold.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submission_v2" / "output")
    parser.add_argument("--batch-size", type=int, default=100_000)
    args = parser.parse_args()

    processed    = args.processed_dir
    candidates   = processed / "test_candidate_pairs_v2.parquet"
    source1      = processed / "test_source1.parquet"
    source2      = processed / "test_source2.parquet"
    source3      = processed / "test_source3.parquet"

    for p in [candidates, source1, source2, source3, args.model, args.threshold]:
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")

    metadata  = json.loads(args.threshold.read_text(encoding="utf-8"))
    threshold = metadata["threshold"]
    saved_features = metadata.get("feature_columns", [])
    if saved_features != FEATURE_COLUMNS_V2:
        raise RuntimeError("Feature schema mismatch between threshold file and infer_v2.py")

    model = lgb.Booster(model_file=args.model.as_posix())
    if model.num_feature() != len(FEATURE_COLUMNS_V2):
        raise RuntimeError(
            f"Model has {model.num_feature()} features; expected {len(FEATURE_COLUMNS_V2)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    positive_pairs = args.output_dir / ".v2_positive_pairs.tsv"

    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute(f"PRAGMA memory_limit='{os.environ.get('DUCKDB_MEMORY_LIMIT', '8GB')}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(f"PRAGMA temp_directory='{temp_dir.as_posix()}'")
    con.execute("PRAGMA max_temp_directory_size='30GB'")

    t0 = time.time()
    total = predicted = 0
    with positive_pairs.open("w", encoding="utf-8", newline="") as fh:
        fh.write("source1_entity_id\tcandidate_entity_id\n")
        reader = con.execute(
            sql_feature_query_v2(candidates, source1, source2, source3)
        ).to_arrow_reader(batch_size=args.batch_size)
        for batch in reader:
            names = batch.schema.names
            cols  = {n: batch.column(names.index(n)) for n in names}
            feats = np.column_stack([
                np.asarray(cols[n].to_numpy(zero_copy_only=False), dtype=np.float32)
                for n in FEATURE_COLUMNS_V2
            ])
            scores = model.predict(feats)
            s1_ids  = cols["source1_entity_id"].to_pylist()
            cand_ids = cols["candidate_entity_id"].to_pylist()
            for s1, cid, score in zip(s1_ids, cand_ids, scores):
                total += 1
                if float(score) >= threshold:
                    fh.write(f"{s1}\t{cid}\n")
                    predicted += 1

    print(f"Scored: {total:,}  Predicted matches: {predicted:,}  Threshold: {threshold:.4f}")

    # Build candidate_pairs.tsv using Polars (quote_style='never')
    s1_df = pl.read_parquet(source1, columns=["entity_id"]).rename({"entity_id": "source1_entity_id"}).sort("source1_entity_id")
    cand_df = (
        pl.read_parquet(candidates, columns=["source1_entity_id", "candidate_entity_id"])
        .sort(["source1_entity_id", "candidate_entity_id"])
        .group_by("source1_entity_id", maintain_order=True)
        .agg(pl.col("candidate_entity_id").implode().list.join(",").alias("candidate_entity_ids"))
    )
    cand_final = s1_df.join(cand_df, on="source1_entity_id", how="left").with_columns(
        pl.col("candidate_entity_ids").fill_null("")
    )
    cand_final.write_csv(args.output_dir / "candidate_pairs.tsv", separator="\t", quote_style="never")
    print(f"candidate_pairs.tsv: {len(cand_final):,} rows")

    # Build matching_results.tsv using Polars (quote_style='never')
    pos_df = (
        pl.read_csv(positive_pairs, separator="\t", has_header=True,
                    schema={"source1_entity_id": pl.String, "candidate_entity_id": pl.String})
        .filter(pl.col("candidate_entity_id").is_not_null() & (pl.col("candidate_entity_id") != ""))
        .sort(["source1_entity_id", "candidate_entity_id"])
        .group_by("source1_entity_id", maintain_order=True)
        .agg(pl.col("candidate_entity_id").implode().list.join(",").alias("matched_entity_ids"))
    )
    match_final = s1_df.join(pos_df, on="source1_entity_id", how="left").with_columns(
        pl.col("matched_entity_ids").fill_null("")
    )
    match_final.write_csv(args.output_dir / "matching_results.tsv", separator="\t", quote_style="never")
    print(f"matching_results.tsv: {len(match_final):,} rows")

    positive_pairs.unlink(missing_ok=True)
    print(f"Total inference time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
