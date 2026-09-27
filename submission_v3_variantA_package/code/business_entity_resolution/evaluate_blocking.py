from pathlib import Path
import duckdb


ROOT = Path(__file__).resolve().parents[1]

GROUND_TRUTH = (
    ROOT / "dataset" / "train" / "train_ground_truth.tsv"
)

CANDIDATES = (
    ROOT /
    "data_processed" /
    "train_candidate_pairs.parquet"
)


def main():
    con = duckdb.connect()

    print("Reading ground truth...")

    result = con.execute(f"""
        WITH truth AS (
            SELECT
                source1_entity_id,
                TRIM(match_id) AS candidate_entity_id
            FROM read_csv(
                '{GROUND_TRUTH.as_posix()}',
                delim='\\t',
                header=true
            ),
            UNNEST(
                STRING_SPLIT(
                    COALESCE(matched_entity_ids, ''),
                    ','
                )
            ) AS u(match_id)
            WHERE TRIM(match_id) <> ''
        ),

        candidates AS (
            SELECT DISTINCT
                source1_entity_id,
                candidate_entity_id
            FROM read_parquet(
                '{CANDIDATES.as_posix()}'
            )
        ),

        stats AS (
            SELECT
                COUNT(*) AS total_true_pairs,

                COUNT(
                    CASE
                        WHEN c.candidate_entity_id IS NOT NULL
                        THEN 1
                    END
                ) AS covered_true_pairs

            FROM truth t
            LEFT JOIN candidates c
                ON t.source1_entity_id =
                   c.source1_entity_id
                AND t.candidate_entity_id =
                    c.candidate_entity_id
        )

        SELECT
            total_true_pairs,
            covered_true_pairs,
            100.0 *
            covered_true_pairs /
            NULLIF(total_true_pairs, 0)
            AS blocking_recall
        FROM stats
    """).fetchone()

    total_true = result[0]
    covered = result[1]
    recall = result[2]

    candidate_count = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet(
            '{CANDIDATES.as_posix()}'
        )
        """
    ).fetchone()[0]

    s1_covered = con.execute(
        f"""
        SELECT COUNT(DISTINCT source1_entity_id)
        FROM read_parquet(
            '{CANDIDATES.as_posix()}'
        )
        """
    ).fetchone()[0]

    print("\n" + "=" * 80)
    print("BLOCKING EVALUATION")
    print("=" * 80)
    print(f"True match pairs:       {total_true:,}")
    print(f"True pairs recovered:   {covered:,}")
    print(f"Blocking recall:        {recall:.4f}%")
    print(f"Candidate pairs:        {candidate_count:,}")
    print(f"S1 entities with candidates: {s1_covered:,}")


if __name__ == "__main__":
    main()