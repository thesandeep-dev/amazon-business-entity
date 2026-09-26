from pathlib import Path
import os
import duckdb


ROOT = Path(__file__).resolve().parents[1]

GROUND_TRUTH = ROOT / "dataset" / "train" / "train_ground_truth.tsv"
S1 = ROOT / "data_processed" / "train_source1.parquet"
S2 = ROOT / "data_processed" / "train_source2.parquet"
S3 = ROOT / "data_processed" / "train_source3.parquet"


CAPS = [10, 25, 50, 100]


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
    print("BLOCK SIZE / RECALL AUDIT")
    print("=" * 90)

    # ---------------------------------------------------------
    # TRUE PAIRS
    # ---------------------------------------------------------

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW truth AS
        SELECT
            source1_entity_id,
            TRIM(u.match_id) AS matched_entity_id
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

    # ---------------------------------------------------------
    # SOURCE 1
    # ---------------------------------------------------------

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW source1 AS
        SELECT
            entity_id,
            country_normalized,
            normalized_name,
            normalized_address,
            name_first_token,
            address_first_number
        FROM read_parquet('{S1.as_posix()}')
    """)

    # ---------------------------------------------------------
    # TARGET SOURCES
    # ---------------------------------------------------------

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW target AS

        SELECT
            entity_id,
            country_normalized,
            normalized_name,
            normalized_address,
            name_first_token,
            address_first_number,
            'S2' AS source
        FROM read_parquet('{S2.as_posix()}')

        UNION ALL

        SELECT
            entity_id,
            country_normalized,
            normalized_name,
            normalized_address,
            name_first_token,
            address_first_number,
            'S3' AS source
        FROM read_parquet('{S3.as_posix()}')
    """)

    # ---------------------------------------------------------
    # TRUE PAIRS WITH THEIR RECORD FEATURES
    # ---------------------------------------------------------

    con.execute("""
        CREATE OR REPLACE TEMP VIEW true_pairs AS

        SELECT
            t.source1_entity_id,
            t.matched_entity_id,

            s.country_normalized AS country_normalized,

            s.name_first_token AS s_first,
            s.address_first_number AS s_number,
            s.normalized_name AS s_name,

            x.name_first_token AS x_first,
            x.address_first_number AS x_number,
            x.normalized_name AS x_name,

            x.source AS target_source

        FROM truth t

        JOIN source1 s
            ON t.source1_entity_id = s.entity_id

        JOIN target x
            ON t.matched_entity_id = x.entity_id
    """)

    print("\nCalculating block coverage at different bucket sizes...\n")

    blocks = {
        "first_token": """
            country_normalized || '|' || name_first_token
        """,

        "prefix4": """
            country_normalized || '|' || SUBSTR(normalized_name, 1, 4)
        """,

        "prefix6": """
            country_normalized || '|' || SUBSTR(normalized_name, 1, 6)
        """,

        "prefix4_number": """
            country_normalized || '|' ||
            SUBSTR(normalized_name, 1, 4) || '|' ||
            address_first_number
        """,

        "first_token_number": """
            country_normalized || '|' ||
            name_first_token || '|' ||
            address_first_number
        """,
    }

    total_true = con.execute(
        "SELECT COUNT(*) FROM true_pairs"
    ).fetchone()[0]

    print(f"Total true matches: {total_true:,}\n")

    for block_name, expr in blocks.items():

        print("=" * 90)
        print(block_name)
        print("=" * 90)

        for cap in CAPS:

            # -------------------------------------------------
            # Candidate-block coverage on TRUE matches
            # -------------------------------------------------

            query = f"""
                WITH target_keys AS (
                    SELECT
                        entity_id,
                        source,
                        {expr} AS block_key
                    FROM target
                    WHERE {expr} <> ''
                ),

                valid_keys AS (
                    SELECT
                        source,
                        block_key
                    FROM target_keys
                    GROUP BY
                        source,
                        block_key
                    HAVING COUNT(*) <= {cap}
                )

                SELECT COUNT(*)

                FROM true_pairs tp

                JOIN valid_keys vk
                    ON tp.target_source = vk.source
                   AND (
                        CASE
                            WHEN '{block_name}' = 'first_token'
                            THEN tp.country_normalized || '|' || tp.x_first

                            WHEN '{block_name}' = 'prefix4'
                            THEN tp.country_normalized || '|' ||
                                 SUBSTR(tp.x_name, 1, 4)

                            WHEN '{block_name}' = 'prefix6'
                            THEN tp.country_normalized || '|' ||
                                 SUBSTR(tp.x_name, 1, 6)

                            WHEN '{block_name}' = 'prefix4_number'
                            THEN tp.country_normalized || '|' ||
                                 SUBSTR(tp.x_name, 1, 4) || '|' ||
                                 tp.x_number

                            WHEN '{block_name}' = 'first_token_number'
                            THEN tp.country_normalized || '|' ||
                                 tp.x_first || '|' ||
                                 tp.x_number

                        END
                   ) = vk.block_key
            """

            covered = con.execute(query).fetchone()[0]
            recall = 100.0 * covered / total_true

            # -------------------------------------------------
            # Candidate volume estimate
            # -------------------------------------------------

            candidate_query = f"""
                WITH s1keys AS (
                    SELECT
                        country_normalized AS country_normalized,
                        entity_id AS s1_id,
                        {expr} AS block_key
                    FROM source1
                    WHERE {expr} <> ''
                ),

                targetkeys AS (
                    SELECT
                        source,
                        entity_id,
                        {expr} AS block_key
                    FROM target
                    WHERE {expr} <> ''
                ),

                valid AS (
                    SELECT
                        source,
                        block_key,
                        COUNT(*) AS target_count
                    FROM targetkeys
                    GROUP BY
                        source,
                        block_key
                    HAVING COUNT(*) <= {cap}
                )

                SELECT
                    SUM(v.target_count)

                FROM s1keys s

                JOIN valid v
                    ON s.block_key = v.block_key
            """

            candidates = con.execute(
                candidate_query
            ).fetchone()[0]

            candidates = candidates or 0

            print(
                f"cap={cap:3d}  "
                f"recall={recall:7.2f}%  "
                f"candidatesâ‰ˆ{candidates:,}"
            )

    print("\n" + "=" * 90)
    print("AUDIT COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
