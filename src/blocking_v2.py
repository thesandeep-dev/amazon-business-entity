"""
blocking_v2.py  –  Expanded blocking with 9 rules (3 baseline + 6 new).

Writes to:
  data_processed/train_candidate_pairs_v2.parquet   (--split train)
  data_processed/test_candidate_pairs_v2.parquet    (--split test)

Does NOT overwrite the baseline candidate parquets.
"""
from pathlib import Path
import argparse
import os
import duckdb


ROOT = Path(__file__).resolve().parents[1]

MAX_BLOCK_SIZE = 100

# Baseline rules (same as blocking.py)
BLOCKS_BASELINE = [
    (
        "exact_name",
        "country_normalized || '|' || normalized_name",
        "normalized_name <> ''",
    ),
    (
        "exact_address",
        "country_normalized || '|' || normalized_address",
        "normalized_address <> ''",
    ),
    (
        "name_number",
        "country_normalized || '|' || name_first_token || '|' || address_first_number",
        "name_first_token <> '' AND address_first_number <> ''",
    ),
]

# Six new rules agreed in experiment reports
BLOCKS_NEW = [
    (
        # 1. token2_name: country + first name token + second name token
        # Recovered 22.8% of missed pairs — highest-value rule
        "token2_name",
        "country_normalized || '|' || name_first_token || '|' || name_tokens[2]",
        "name_first_token <> '' AND array_length(name_tokens) >= 2 "
        "AND name_tokens[2] IS NOT NULL AND name_tokens[2] <> ''",
    ),
    (
        # 2. name_prefix4: country + first 4 chars of normalized name
        "name_prefix4",
        "country_normalized || '|' || left(normalized_name, 4)",
        "length(normalized_name) >= 4",
    ),
    (
        # 3. name_prefix3_addr_num: country + first 3 name chars + address number
        "name_prefix3_addr",
        "country_normalized || '|' || left(normalized_name, 3) || '|' || address_first_number",
        "length(normalized_name) >= 3 AND address_first_number <> ''",
    ),
    (
        # 4. addr_num_prefix2: country + address number + first 2 name chars
        "addr_num_prefix2",
        "country_normalized || '|' || address_first_number || '|' || left(normalized_name, 2)",
        "address_first_number <> '' AND length(normalized_name) >= 2",
    ),
    (
        # 5. exact_numeric_tokens: country + sorted address numeric tokens + first name token
        "exact_numeric",
        "country_normalized || '|' || array_to_string(list_sort(numeric_tokens), '|') || '|' || name_first_token",
        "array_length(numeric_tokens) >= 1 AND name_first_token <> ''",
    ),
    (
        # 6. sorted_name: country + sorted unique name token set (handles word-order variants)
        "sorted_name",
        "country_normalized || '|' || array_to_string(list_sort(list_distinct(name_tokens)), ' ')",
        "array_length(name_tokens) >= 2",
    ),
]

ALL_BLOCKS = BLOCKS_BASELINE + BLOCKS_NEW


def get_paths(split: str):
    base = ROOT / "data_processed"
    if split == "train":
        return (
            base / "train_source1.parquet",
            base / "train_source2.parquet",
            base / "train_source3.parquet",
        )
    return (
        base / "test_source1.parquet",
        base / "test_source2.parquet",
        base / "test_source3.parquet",
    )


def prepare_views(con, source1_path, target_path):
    """Create temp views exposing all fields needed by the block key expressions."""
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW source1 AS
        SELECT
            entity_id,
            country_normalized,
            normalized_name,
            normalized_address,
            name_first_token,
            address_first_number,
            name_tokens,
            numeric_tokens
        FROM read_parquet('{source1_path.as_posix()}')
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW target AS
        SELECT
            entity_id,
            country_normalized,
            normalized_name,
            normalized_address,
            name_first_token,
            address_first_number,
            name_tokens,
            numeric_tokens
        FROM read_parquet('{target_path.as_posix()}')
    """)


def build_block(con, split, candidate_source, block_name, key_expr, condition, evidence_dir):
    output_path = evidence_dir / f"{split}_{candidate_source}_{block_name}_v2.parquet"

    print(f"  Block: {block_name}")

    query = f"""
        WITH target_keys AS (
            SELECT
                entity_id,
                {key_expr} AS block_key
            FROM target
            WHERE {condition}
        ),

        valid_keys AS (
            SELECT block_key
            FROM target_keys
            GROUP BY block_key
            HAVING COUNT(*) <= {MAX_BLOCK_SIZE}
        ),

        source_keys AS (
            SELECT
                entity_id,
                {key_expr} AS block_key
            FROM source1
            WHERE {condition}
        )

        SELECT
            s.entity_id AS source1_entity_id,
            t.entity_id AS candidate_entity_id,
            '{candidate_source}' AS candidate_source,
            '{block_name}' AS block_type

        FROM source_keys s

        INNER JOIN valid_keys v
            ON s.block_key = v.block_key

        INNER JOIN target_keys t
            ON s.block_key = t.block_key
    """

    con.execute(f"""
        COPY ({query})
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{output_path.as_posix()}')"
    ).fetchone()[0]
    print(f"    Written: {count:,}")

    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--reuse-evidence", action="store_true", help="Reuse existing evidence parquet files instead of regenerating them.")
    args = parser.parse_args()

    s1_path, s2_path, s3_path = get_paths(args.split)

    evidence_dir = ROOT / "data_processed" / "blocking_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    if not args.reuse_evidence:
        # Remove old v2 evidence files for this split only
        for file in evidence_dir.glob(f"{args.split}_*_v2.parquet"):
            file.unlink()

    output_path = ROOT / "data_processed" / f"{args.split}_candidate_pairs_v2.parquet"
    if output_path.exists():
        output_path.unlink()

    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='10GB'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(f"PRAGMA temp_directory='{temp_dir.as_posix()}'")
    con.execute("PRAGMA max_temp_directory_size='50GB'")

    print("=" * 90)
    print(f"BLOCKING V2 — {args.split.upper()} — {len(ALL_BLOCKS)} rules")
    print("=" * 90)

    if not args.reuse_evidence:
        for target_path, source_name in [(s2_path, "S2"), (s3_path, "S3")]:
            print(f"\nGenerating candidates: S1 vs {source_name}")
            prepare_views(con, s1_path, target_path)

            for block_name, key_expr, condition in ALL_BLOCKS:
                build_block(
                    con, args.split, source_name, block_name, key_expr, condition, evidence_dir
                )
    else:
        print("\nReusing existing evidence files from data_processed/blocking_evidence/...")

    print("\nCombining evidence (fast vectorized query)...")

    evidence_glob = evidence_dir / f"{args.split}_*_v2.parquet"

    con.execute(f"""
        COPY
        (
            SELECT
                source1_entity_id,
                candidate_entity_id,
                candidate_source,
                COUNT(block_type) AS block_count,
                STRING_AGG(block_type, '|') AS block_types

            FROM read_parquet('{evidence_glob.as_posix()}')

            GROUP BY source1_entity_id, candidate_entity_id, candidate_source
        )
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    total = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{output_path.as_posix()}')"
    ).fetchone()[0]
    covered = con.execute(
        f"SELECT COUNT(DISTINCT source1_entity_id) FROM read_parquet('{output_path.as_posix()}')"
    ).fetchone()[0]

    print("\n" + "=" * 90)
    print(f"BLOCKING V2 COMPLETE — {args.split.upper()}")
    print("=" * 90)
    print(f"Candidate pairs:     {total:,}")
    print(f"S1 entities covered: {covered:,}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
