from pathlib import Path
import argparse
import os
import duckdb


ROOT = Path(__file__).resolve().parents[1]

MAX_BLOCK_SIZE = 100

# Start with only narrow blocks.
# We deliberately removed broad blocks that created tens of millions of rows.
BLOCKS = [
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
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW source1 AS
        SELECT
            entity_id,
            country_normalized,
            normalized_name,
            normalized_address,
            name_first_token,
            address_first_number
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
            address_first_number
        FROM read_parquet('{target_path.as_posix()}')
    """)


def build_block(
    con,
    split,
    candidate_source,
    block_name,
    key_expr,
    condition,
    evidence_dir,
):
    output_path = (
        evidence_dir /
        f"{split}_{candidate_source}_{block_name}.parquet"
    )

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
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """)

    count = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet('{output_path.as_posix()}')
        """
    ).fetchone()[0]

    print(f"    Written: {count:,}")

    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        required=True,
    )
    args = parser.parse_args()

    s1_path, s2_path, s3_path = get_paths(args.split)

    evidence_dir = (
        ROOT /
        "data_processed" /
        "blocking_evidence"
    )

    evidence_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove old evidence files.
    for file in evidence_dir.glob(
        f"{args.split}_*.parquet"
    ):
        file.unlink()

    output_path = (
        ROOT /
        "data_processed" /
        f"{args.split}_candidate_pairs.parquet"
    )

    if output_path.exists():
        output_path.unlink()

    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))

    temp_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    con = duckdb.connect()

    # Safe settings for a 16 GB machine.
    con.execute("PRAGMA threads=2")
    con.execute("PRAGMA memory_limit='8GB'")
    con.execute(
        "PRAGMA preserve_insertion_order=false"
    )
    con.execute(
        f"PRAGMA temp_directory='{temp_dir.as_posix()}'"
    )
    con.execute(
        "PRAGMA max_temp_directory_size='30GB'"
    )

    print("=" * 90)
    print("AMAZON ML CHALLENGE - MEMORY-SAFE BLOCKING")
    print("=" * 90)

    for target_path, source_name in [
        (s2_path, "S2"),
        (s3_path, "S3"),
    ]:

        print(f"\nGenerating candidates for {source_name}")
        print(f"Target: {target_path.name}")

        prepare_views(
            con,
            s1_path,
            target_path,
        )

        for (
            block_name,
            key_expr,
            condition,
        ) in BLOCKS:

            build_block(
                con,
                args.split,
                source_name,
                block_name,
                key_expr,
                condition,
                evidence_dir,
            )

    print("\nCombining block evidence...")

    evidence_glob = (
        evidence_dir /
        f"{args.split}_*.parquet"
    )

    con.execute(f"""
        COPY
        (
            SELECT
                source1_entity_id,
                candidate_entity_id,
                candidate_source,
                COUNT(DISTINCT block_type)
                    AS block_count,
                STRING_AGG(
                    DISTINCT block_type,
                    '|'
                ) AS block_types

            FROM read_parquet(
                '{evidence_glob.as_posix()}'
            )

            GROUP BY
                source1_entity_id,
                candidate_entity_id,
                candidate_source
        )

        TO '{output_path.as_posix()}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """)

    total = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet(
            '{output_path.as_posix()}'
        )
        """
    ).fetchone()[0]

    covered = con.execute(
        f"""
        SELECT COUNT(DISTINCT source1_entity_id)
        FROM read_parquet(
            '{output_path.as_posix()}'
        )
        """
    ).fetchone()[0]

    print("\n" + "=" * 90)
    print("BLOCKING COMPLETE")
    print("=" * 90)

    print(f"Candidate pairs:     {total:,}")
    print(f"S1 entities covered: {covered:,}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()