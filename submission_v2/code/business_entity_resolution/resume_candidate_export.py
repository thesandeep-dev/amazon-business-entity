"""
Recovery script: src/resume_candidate_export.py

Generates submission_v2/output/candidate_pairs.tsv safely from
data_processed/test_candidate_pairs_v2.parquet and data_processed/test_source1.parquet.

Requirements fulfilled:
1. Low memory bounded range batching (5 range partitions on S1 IDs).
2. Exactly 1,732,544 rows with official header: source1_entity_id\tcandidate_entity_ids
3. Preserves all candidate pairs; handles zero-candidate S1 entities with empty string.
4. Writes to temporary file submission_v2/output/.tmp_candidate_pairs.tsv first.
5. Conservative memory (3GB) and thread (2) limits with DuckDB range predicate filtering.
6. Comprehensive post-generation audit & validation (unique IDs, header, total row count, missing check).
7. Atomic replace after validation passes, preserving old file as candidate_pairs.tsv.bak.
"""

import sys
import os
import time
import shutil
import duckdb

sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_S1 = os.path.join(ROOT, "data_processed", "test_source1.parquet")
TEST_CANDIDATES = os.path.join(ROOT, "data_processed", "test_candidate_pairs_v2.parquet")
OUTPUT_DIR = os.path.join(ROOT, "submission_v2", "output")
TMP_OUTPUT = os.path.join(OUTPUT_DIR, ".tmp_candidate_pairs.tsv")
FINAL_OUTPUT = os.path.join(OUTPUT_DIR, "candidate_pairs.tsv")
BACKUP_OUTPUT = os.path.join(OUTPUT_DIR, "candidate_pairs.tsv.bak")

NUM_RANGES = 5  # Split 1.73M S1 entities into 5 ranges of ~346k entities each

def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("==================================================")
    print("V2 CANDIDATE PAIRS EXPORT RECOVERY (5-RANGE BATCH)")
    print("==================================================")

    # 1. Fetch test S1 entity IDs in sorted order
    con = duckdb.connect()
    con.execute("PRAGMA threads=2")
    con.execute("PRAGMA memory_limit='3GB'")

    print("\n[Step 1/4] Loading test S1 entity IDs...")
    s1_rows = con.execute(f"""
        SELECT entity_id
        FROM read_parquet('{TEST_S1.replace('\\', '/')}')
        ORDER BY entity_id
    """).fetchall()
    s1_ids = [r[0] for r in s1_rows]
    total_s1 = len(s1_ids)
    print(f"  Total Test S1 Entities: {total_s1:,}")

    cand_count = con.execute(f"SELECT count(*) FROM read_parquet('{TEST_CANDIDATES.replace('\\', '/')}')").fetchone()[0]
    print(f"  Total Test Candidate Pairs: {cand_count:,}")
    con.close()

    # 2. Write to temporary output file in 5 range batches
    print(f"\n[Step 2/4] Exporting candidate pairs in {NUM_RANGES} range batches...")
    if os.path.exists(TMP_OUTPUT):
        os.remove(TMP_OUTPUT)

    with open(TMP_OUTPUT, 'w', encoding='utf-8') as f_out:
        f_out.write("source1_entity_id\tcandidate_entity_ids\n")

    chunk_size = (total_s1 + NUM_RANGES - 1) // NUM_RANGES
    total_written = 0

    for r_idx in range(NUM_RANGES):
        t_range = time.time()
        start_i = r_idx * chunk_size
        end_i = min((r_idx + 1) * chunk_size, total_s1)
        if start_i >= total_s1:
            break

        range_s1_ids = s1_ids[start_i:end_i]
        min_id = range_s1_ids[0]
        max_id = range_s1_ids[-1]

        print(f"\n  Range {r_idx+1}/{NUM_RANGES}: {len(range_s1_ids):,} S1 IDs ['{min_id}' .. '{max_id}']...")

        r_con = duckdb.connect()
        r_con.execute("PRAGMA memory_limit='3GB'")
        r_con.execute("PRAGMA threads=2")

        query = f"""
            SELECT source1_entity_id, STRING_AGG(candidate_entity_id, ',') AS candidates
            FROM read_parquet('{TEST_CANDIDATES.replace('\\', '/')}')
            WHERE source1_entity_id >= '{min_id}' AND source1_entity_id <= '{max_id}'
            GROUP BY source1_entity_id
        """
        results = r_con.execute(query).fetchall()
        r_con.close()

        cand_map = {row[0]: row[1] for row in results if row[1] is not None}

        # Append to TSV for all S1 IDs in this range (in exact S1 order)
        with open(TMP_OUTPUT, 'a', encoding='utf-8') as f_out:
            for s1_id in range_s1_ids:
                cands = cand_map.get(s1_id, '')
                f_out.write(f"{s1_id}\t{cands}\n")

        total_written += len(range_s1_ids)
        del cand_map
        del results

        elapsed_r = time.time() - t_range
        tmp_curr_size = os.path.getsize(TMP_OUTPUT)
        print(f"  ✓ Range {r_idx+1} done in {elapsed_r:.1f}s | TSV size: {tmp_curr_size:,} bytes | Total written: {total_written:,}/{total_s1:,}")

    # 3. Post-generation validation
    print("\n[Step 3/4] Running strict validation checks on exported TSV...")
    val_con = duckdb.connect()
    val_con.execute("PRAGMA threads=4")

    row_count = val_con.execute(f"""
        SELECT count(*)
        FROM read_csv('{TMP_OUTPUT.replace('\\', '/')}', delim='\t', header=true, quote='',
                     columns={{'source1_entity_id':'VARCHAR', 'candidate_entity_ids':'VARCHAR'}})
    """).fetchone()[0]

    unique_s1_count = val_con.execute(f"""
        SELECT count(DISTINCT source1_entity_id)
        FROM read_csv('{TMP_OUTPUT.replace('\\', '/')}', delim='\t', header=true, quote='',
                     columns={{'source1_entity_id':'VARCHAR', 'candidate_entity_ids':'VARCHAR'}})
    """).fetchone()[0]

    missing_ids_count = val_con.execute(f"""
        SELECT count(*)
        FROM read_parquet('{TEST_S1.replace('\\', '/')}') s1
        LEFT JOIN read_csv('{TMP_OUTPUT.replace('\\', '/')}', delim='\t', header=true, quote='',
                           columns={{'source1_entity_id':'VARCHAR', 'candidate_entity_ids':'VARCHAR'}}) t
        ON s1.entity_id = t.source1_entity_id
        WHERE t.source1_entity_id IS NULL
    """).fetchone()[0]

    val_con.close()

    print(f"  - Total Data Rows: {row_count:,} (Expected: {total_s1:,})")
    print(f"  - Unique S1 Entity IDs: {unique_s1_count:,} (Expected: {total_s1:,})")
    print(f"  - Missing S1 Entity IDs: {missing_ids_count:,} (Expected: 0)")

    with open(TMP_OUTPUT, 'r', encoding='utf-8') as f:
        header = f.readline().strip()
    print(f"  - Header line: '{header}' (Expected: 'source1_entity_id\tcandidate_entity_ids')")

    assert header == "source1_entity_id\tcandidate_entity_ids", f"Invalid header: {header}"
    assert row_count == total_s1, f"Row count mismatch! {row_count} vs expected {total_s1}"
    assert unique_s1_count == total_s1, f"Duplicate S1 IDs found! {unique_s1_count} unique vs expected {total_s1}"
    assert missing_ids_count == 0, f"Missing {missing_ids_count} test S1 entity IDs!"
    print("  ✓ ALL VALIDATION CHECKS PASSED!")

    # 4. Atomic Replacement & Backup
    print("\n[Step 4/4] Replacing old file with verified candidate_pairs.tsv...")
    if os.path.exists(FINAL_OUTPUT):
        print(f"  Backing up existing file to {BACKUP_OUTPUT}...")
        if os.path.exists(BACKUP_OUTPUT):
            os.remove(BACKUP_OUTPUT)
        os.rename(FINAL_OUTPUT, BACKUP_OUTPUT)

    os.rename(TMP_OUTPUT, FINAL_OUTPUT)
    final_size = os.path.getsize(FINAL_OUTPUT)
    print(f"  ✓ Successfully replaced candidate_pairs.tsv ({final_size:,} bytes)")
    print(f"\n==================================================")
    print(f"RECOVERY COMPLETE in {time.time() - t0:.1f}s")
    print("==================================================")

if __name__ == "__main__":
    main()
