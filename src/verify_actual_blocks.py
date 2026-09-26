from pathlib import Path
import os
import duckdb

ROOT = Path(__file__).resolve().parents[1]

GROUND_TRUTH = ROOT / "dataset" / "train" / "train_ground_truth.tsv"
EVIDENCE = ROOT / "data_processed" / "blocking_evidence"


def main():
    temp_dir = Path(os.environ.get("DUCKDB_TEMP_DIR", ROOT / "duckdb_tmp"))
    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='8GB'")
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute(
        f"PRAGMA temp_directory='{temp_dir.as_posix()}'"
    )
    con.execute(
        "PRAGMA max_temp_directory_size='30GB'"
    )

    print("=" * 90)
    print("VERIFYING ACTUAL BLOCK FILES")
    print("=" * 90)

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW truth AS
        SELECT
            source1_entity_id,
            TRIM(u.match_id) AS candidate_entity_id
        FROM read_csv(
            '{GROUND_TRUTH.as_posix()}',
            delim='\\t',
            header=true
        )
        CROSS JOIN UNNEST(
            STRING_SPLIT(
                COALESCE(matched_entity_ids, ''),
                ','
            )
        ) AS u(match_id)
        WHERE TRIM(u.match_id) <> ''
    """)

    total_true = con.execute(
        "SELECT COUNT(*) FROM truth"
    ).fetchone()[0]

    print(f"\nTotal true pairs: {total_true:,}\n")

    files = [
        ("S2 exact_name", EVIDENCE / "train_S2_exact_name.parquet"),
        ("S2 exact_address", EVIDENCE / "train_S2_exact_address.parquet"),
        ("S2 name_number", EVIDENCE / "train_S2_name_number.parquet"),
        ("S3 exact_name", EVIDENCE / "train_S3_exact_name.parquet"),
        ("S3 exact_address", EVIDENCE / "train_S3_exact_address.parquet"),
        ("S3 name_number", EVIDENCE / "train_S3_name_number.parquet"),
    ]

    covered_pairs = set()

    for label, path in files:

        print(f"Checking: {label}")

        if not path.exists():
            print("  FILE MISSING")
            continue

        # Count candidates in the actual block.
        candidate_count = con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{path.as_posix()}')
            """
        ).fetchone()[0]

        # Count true matches contained in this actual block.
        covered = con.execute(
            f"""
            SELECT COUNT(*)
            FROM truth t
            INNER JOIN read_parquet('{path.as_posix()}') c
                ON t.source1_entity_id =
                   c.source1_entity_id
               AND t.candidate_entity_id =
                   c.candidate_entity_id
            """
        ).fetchone()[0]

        # Deduplicate the true pairs for cumulative coverage.
        rows = con.execute(
            f"""
            SELECT DISTINCT
                c.source1_entity_id,
                c.candidate_entity_id

            FROM truth t

            INNER JOIN read_parquet('{path.as_posix()}') c
                ON t.source1_entity_id =
                   c.source1_entity_id
               AND t.candidate_entity_id =
                   c.candidate_entity_id
            """
        ).fetchall()

        for row in rows:
            covered_pairs.add(row)

        recall = 100.0 * covered / total_true

        cumulative = (
            100.0 * len(covered_pairs) / total_true
        )

        print(f"  Candidates:        {candidate_count:,}")
        print(f"  True recovered:    {covered:,}")
        print(f"  Block recall:      {recall:.2f}%")
        print(f"  Cumulative recall: {cumulative:.2f}%")
        print()

    print("=" * 90)
    print("FINAL ACTUAL-BLOCK COVERAGE")
    print("=" * 90)

    print(f"Unique true pairs recovered: {len(covered_pairs):,}")
    print(
        f"Actual block recall: "
        f"{100.0 * len(covered_pairs) / total_true:.2f}%"
    )


if __name__ == "__main__":
    main()