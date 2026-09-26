from pathlib import Path
import os
import duckdb


ROOT = Path(__file__).resolve().parents[1]

EVIDENCE_DIR = (
    ROOT / "data_processed" / "blocking_evidence"
)

PARTITION_DIR = (
    ROOT / "data_processed" / "candidate_partitions"
)

FINAL_OUTPUT = (
    ROOT / "data_processed" / "train_candidate_pairs.parquet"
)

N_BUCKETS = 64


def main():
    print("=" * 90)
    print("COMBINING BLOCKING EVIDENCE")
    print("=" * 90)

    PARTITION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove old partition outputs.
    for path in PARTITION_DIR.glob("**/*"):
        if path.is_file():
            path.unlink()

    if FINAL_OUTPUT.exists():
        FINAL_OUTPUT.unlink()

    con = duckdb.connect()

    con.execute("PRAGMA threads=2")
    con.execute("PRAGMA memory_limit='6GB'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(
        f"PRAGMA temp_directory='{temp_dir.as_posix()}'"
    )
    con.execute(
        "PRAGMA max_temp_directory_size='30GB'"
    )

    evidence_glob = (
        EVIDENCE_DIR / "train_*.parquet"
    )

    # ---------------------------------------------------------
    # PHASE 1:
    # Partition all evidence rows by hash(source1, candidate).
    #
    # Same candidate pair ALWAYS goes into the same bucket.
    # ---------------------------------------------------------

    print("\nPhase 1/3: partitioning evidence...")

    con.execute(f"""
        COPY
        (
            SELECT
                source1_entity_id,
                candidate_entity_id,
                candidate_source,
                block_type,

                hash(
                    source1_entity_id,
                    candidate_entity_id
                ) % {N_BUCKETS} AS bucket

            FROM read_parquet(
                '{evidence_glob.as_posix()}'
            )
        )

        TO '{PARTITION_DIR.as_posix()}'
        (
            FORMAT PARQUET,
            PARTITION_BY (bucket),
            COMPRESSION ZSTD
        )
    """)

    print("Partitioning complete.")

    # ---------------------------------------------------------
    # PHASE 2:
    # Deduplicate EACH bucket independently.
    # ---------------------------------------------------------

    print("\nPhase 2/3: deduplicating buckets...")

    dedup_dir = (
        ROOT /
        "data_processed" /
        "candidate_dedup"
    )

    dedup_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for old in dedup_dir.glob("*.parquet"):
        old.unlink()

    for bucket in range(N_BUCKETS):

        bucket_file = (
            PARTITION_DIR /
            f"bucket={bucket}"
        )

        if not bucket_file.exists():
            continue

        output_file = (
            dedup_dir /
            f"bucket_{bucket:03d}.parquet"
        )

        print(
            f"  Bucket {bucket + 1:02d}/{N_BUCKETS}"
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
                    '{bucket_file.as_posix()}/*.parquet'
                )

                GROUP BY
                    source1_entity_id,
                    candidate_entity_id,
                    candidate_source
            )

            TO '{output_file.as_posix()}'
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD
            )
        """)

    print("\nBucket deduplication complete.")

    # ---------------------------------------------------------
    # PHASE 3:
    # Concatenate deduplicated buckets.
    #
    # No global deduplication is needed because the hash
    # guarantees a candidate pair belongs to exactly one bucket.
    # ---------------------------------------------------------

    print("\nPhase 3/3: writing final candidate file...")

    dedup_glob = (
        dedup_dir / "bucket_*.parquet"
    )

    con.execute(f"""
        COPY
        (
            SELECT
                source1_entity_id,
                candidate_entity_id,
                candidate_source,
                block_count,
                block_types

            FROM read_parquet(
                '{dedup_glob.as_posix()}'
            )
        )

        TO '{FINAL_OUTPUT.as_posix()}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """)

    total = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet(
            '{FINAL_OUTPUT.as_posix()}'
        )
        """
    ).fetchone()[0]

    s1_count = con.execute(
        f"""
        SELECT COUNT(DISTINCT source1_entity_id)
        FROM read_parquet(
            '{FINAL_OUTPUT.as_posix()}'
        )
        """
    ).fetchone()[0]

    print("\n" + "=" * 90)
    print("COMBINE COMPLETE")
    print("=" * 90)
    print(f"Candidate pairs:     {total:,}")
    print(f"S1 entities covered: {s1_count:,}")
    print(f"Output:")
    print(FINAL_OUTPUT)


if __name__ == "__main__":
    main()