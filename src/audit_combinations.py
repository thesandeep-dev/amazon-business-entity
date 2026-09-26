from pathlib import Path
import os
import duckdb

ROOT = Path(__file__).resolve().parents[1]

GROUND_TRUTH = ROOT / "dataset" / "train" / "train_ground_truth.tsv"
S1 = ROOT / "data_processed" / "train_source1.parquet"
S2 = ROOT / "data_processed" / "train_source2.parquet"
S3 = ROOT / "data_processed" / "train_source3.parquet"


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
    print("BLOCKING COMBINATION AUDIT")
    print("=" * 90)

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

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW target AS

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
    """)

    print("Joining true pairs...")

    con.execute("""
        CREATE OR REPLACE TEMP VIEW true_pairs AS

        SELECT
            t.source1_entity_id,
            t.matched_entity_id,

            s.country_normalized AS s_country,
            s.normalized_name AS s_name,
            s.name_first_token AS s_first,
            s.address_first_number AS s_number,

            x.country_normalized AS x_country,
            x.normalized_name AS x_name,
            x.name_first_token AS x_first,
            x.address_first_number AS x_number

        FROM truth t

        JOIN source1 s
            ON t.source1_entity_id = s.entity_id

        JOIN target x
            ON t.matched_entity_id = x.entity_id
    """)

    print("Calculating combinations...")

    row = con.execute("""
        SELECT

            COUNT(*) AS total,

            -- Current system
            SUM(CASE
                WHEN
                    s_name = x_name
                    OR (
                        s_first = x_first
                        AND s_number = x_number
                        AND s_first <> ''
                        AND s_number <> ''
                    )
                THEN 1 ELSE 0
            END) AS current_name_number,

            -- Prefix + address number
            SUM(CASE
                WHEN
                    LENGTH(s_name) >= 4
                    AND LENGTH(x_name) >= 4
                    AND SUBSTR(s_name, 1, 4)
                        = SUBSTR(x_name, 1, 4)
                    AND s_number = x_number
                    AND s_number <> ''
                THEN 1 ELSE 0
            END) AS prefix4_number,

            SUM(CASE
                WHEN
                    LENGTH(s_name) >= 6
                    AND LENGTH(x_name) >= 6
                    AND SUBSTR(s_name, 1, 6)
                        = SUBSTR(x_name, 1, 6)
                    AND s_number = x_number
                    AND s_number <> ''
                THEN 1 ELSE 0
            END) AS prefix6_number,

            -- Prefix + first token
            SUM(CASE
                WHEN
                    LENGTH(s_name) >= 4
                    AND LENGTH(x_name) >= 4
                    AND SUBSTR(s_name, 1, 4)
                        = SUBSTR(x_name, 1, 4)
                    AND s_first = x_first
                    AND s_first <> ''
                THEN 1 ELSE 0
            END) AS prefix4_first,

            -- First token + number
            SUM(CASE
                WHEN
                    s_first = x_first
                    AND s_number = x_number
                    AND s_first <> ''
                    AND s_number <> ''
                THEN 1 ELSE 0
            END) AS first_number,

            -- First two words, order-insensitive
            SUM(CASE
                WHEN
                    array_to_string(
                        list_sort(
                            list_slice(
                                string_split(s_name, ' '),
                                1,
                                2
                            )
                        ),
                        ' '
                    )
                    =
                    array_to_string(
                        list_sort(
                            list_slice(
                                string_split(x_name, ' '),
                                1,
                                2
                            )
                        ),
                        ' '
                    )
                    AND s_name <> ''
                    AND x_name <> ''
                THEN 1 ELSE 0
            END) AS first_two_sorted

        FROM true_pairs
    """).fetchone()

    labels = [
        "current_name_number",
        "prefix4_number",
        "prefix6_number",
        "prefix4_first",
        "first_number",
        "first_two_sorted",
    ]

    total = row[0]

    print("\n" + "=" * 90)
    print("TRUE-MATCH COVERAGE")
    print("=" * 90)

    print(f"Total true matches: {total:,}\n")

    for label, value in zip(labels, row[1:]):
        pct = 100 * value / total

        print(
            f"{label:25} "
            f"{value:>12,}   "
            f"{pct:7.2f}%"
        )

    print("\n" + "=" * 90)
    print("AUDIT COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()