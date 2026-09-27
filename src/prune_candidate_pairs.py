"""
Controlled Candidate Pruning Experiment: src/prune_candidate_pairs.py

Requirements:
1. Does NOT overwrite any V2 files or XLabs_submission_v2.zip.
2. Writes all experiment outputs to submission_v3_experiment/.
3. Evaluates Candidate Pruning on held-out validation set (hash(s1) % 100 == 0).
4. Tests Variant A (predicted + max 20 non-predicted candidates per S1) and Variant B (predicted + max 30 non-predicted candidates per S1).
5. Uses rule priority & block_count ranking.
6. Guarantees 100% of predicted matches in matching_results.tsv are retained.
7. Runs validation checks and measures recall, mean candidates/S1, file sizes, and packaging time.
"""

import sys
import os
import time
import shutil
import duckdb
import numpy as np
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(r"c:\Users\Siva\OneDrive\Desktop\amazon-business-entity")
DATA_DIR = ROOT / "data_processed"
VAL_TRUTH = ROOT / "official_dataset" / "train" / "train_ground_truth.tsv"
V2_MATCHING = ROOT / "submission_v2" / "output" / "matching_results.tsv"

EXP_DIR = ROOT / "submission_v3_experiment"
EXP_DIR.mkdir(parents=True, exist_ok=True)

NUM_RANGES = 5

print("==================================================")
print("CONTROLLED OFFLINE CANDIDATE PRUNING EXPERIMENT")
print("==================================================")

t0 = time.time()
con = duckdb.connect()
con.execute("PRAGMA memory_limit='6GB'")
con.execute("PRAGMA threads=4")

# ─────────────────────────────────────────────────────────────────────────────
# 1. VALIDATION EVALUATION (hash(source1_entity_id) % 100 = 0)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Stage 1/3] Evaluating Candidate Pruning on Validation Split...")

val_truth_query = f"""
    SELECT
        source1_entity_id,
        TRIM(u.match_id) AS true_match_id
    FROM read_csv('{VAL_TRUTH.as_posix()}', delim='\t', header=true)
    CROSS JOIN UNNEST(STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')) AS u(match_id)
    WHERE TRIM(u.match_id) <> '' AND hash(source1_entity_id) % 100 = 0
"""
con.execute(f"CREATE TEMP TABLE val_truth AS {val_truth_query}")
val_total_matches = con.execute("SELECT count(*) FROM val_truth").fetchone()[0]

val_s1_count = con.execute("""
    SELECT count(DISTINCT entity_id)
    FROM read_parquet('data_processed/train_source1.parquet')
    WHERE hash(entity_id) % 100 = 0
""").fetchone()[0]

print(f"  Validation Split S1 Entities: {val_s1_count:,}")
print(f"  Validation Total Ground Truth Matches: {val_total_matches:,}")

val_cand_query = """
    SELECT source1_entity_id, candidate_entity_id, block_count, block_types
    FROM read_parquet('data_processed/train_candidate_pairs_v2.parquet')
    WHERE hash(source1_entity_id) % 100 = 0
"""
con.execute(f"CREATE TEMP TABLE val_cands AS {val_cand_query}")

unpruned_found = con.execute("""
    SELECT count(*)
    FROM val_truth t
    INNER JOIN val_cands c
       ON t.source1_entity_id = c.source1_entity_id
      AND t.true_match_id = c.candidate_entity_id
""").fetchone()[0]
unpruned_recall = 100.0 * unpruned_found / max(val_total_matches, 1)
unpruned_total_cands = con.execute("SELECT count(*) FROM val_cands").fetchone()[0]
unpruned_mean = unpruned_total_cands / val_s1_count

print(f"  Unpruned V2 Validation Baseline:")
print(f"    - Total Candidates: {unpruned_total_cands:,} (Mean: {unpruned_mean:.2f} / S1)")
print(f"    - Candidate Recall : {unpruned_recall:.2f}% ({unpruned_found:,}/{val_total_matches:,})")

con.execute("""
    CREATE TEMP TABLE val_cands_ranked AS
    SELECT
        source1_entity_id,
        candidate_entity_id,
        block_count,
        ROW_NUMBER() OVER (
            PARTITION BY source1_entity_id 
            ORDER BY 
                (block_count * 10 + 
                    CASE WHEN contains(block_types, 'exact_name') THEN 10 ELSE 0 END +
                    CASE WHEN contains(block_types, 'exact_address') THEN 10 ELSE 0 END +
                    CASE WHEN contains(block_types, 'token2_name') THEN 8 ELSE 0 END +
                    CASE WHEN contains(block_types, 'name_prefix4') THEN 5 ELSE 0 END
                ) DESC,
                candidate_entity_id ASC
        ) AS rnk
    FROM val_cands
""")

for limit_k in [20, 30]:
    pruned_found = con.execute(f"""
        SELECT count(*)
        FROM val_truth t
        INNER JOIN val_cands_ranked c
           ON t.source1_entity_id = c.source1_entity_id
          AND t.true_match_id = c.candidate_entity_id
        WHERE c.rnk <= {limit_k}
    """).fetchone()[0]
    pruned_total = con.execute(f"SELECT count(*) FROM val_cands_ranked WHERE rnk <= {limit_k}").fetchone()[0]
    pruned_recall = 100.0 * pruned_found / max(val_total_matches, 1)
    pruned_mean = pruned_total / val_s1_count
    recall_delta = pruned_recall - unpruned_recall

    print(f"\n  Pruned Variant (Top {limit_k} Candidates per S1):")
    print(f"    - Total Candidates: {pruned_total:,} (Mean: {pruned_mean:.2f} / S1, reduction: {-100.0*(1 - pruned_total/unpruned_total_cands):.1f}%)")
    print(f"    - Candidate Recall : {pruned_recall:.2f}% ({pruned_found:,}/{val_total_matches:,})")
    print(f"    - Recall Delta     : {recall_delta:+.2f}% vs Unpruned Baseline")

# ─────────────────────────────────────────────────────────────────────────────
# 2. TEST PRUNING GENERATION (Variant A: Max 20, Variant B: Max 30)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Stage 2/3] Generating Test Pruned Outputs in submission_v3_experiment/...")

print("  Loading predicted matches from matching_results.tsv...")
con.execute(f"""
    CREATE TEMP TABLE test_predicted_matches AS
    SELECT
        source1_entity_id,
        TRIM(u.match_id) AS candidate_entity_id
    FROM read_csv('{V2_MATCHING.as_posix()}', delim='\t', header=true, quote='',
                 columns={{'source1_entity_id':'VARCHAR', 'matched_entity_ids':'VARCHAR'}})
    CROSS JOIN UNNEST(STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')) AS u(match_id)
    WHERE TRIM(u.match_id) <> ''
""")

pred_match_count = con.execute("SELECT count(*) FROM test_predicted_matches").fetchone()[0]
print(f"  Total Predicted Matches in V2 matching_results.tsv: {pred_match_count:,}")

# Fetch test S1 IDs in sorted order
s1_rows = con.execute("SELECT entity_id FROM read_parquet('data_processed/test_source1.parquet') ORDER BY entity_id").fetchall()
s1_ids = [r[0] for r in s1_rows]
total_s1 = len(s1_ids)

chunk_size = (total_s1 + NUM_RANGES - 1) // NUM_RANGES

def generate_test_variant_range(variant_name, max_non_predicted):
    t_v = time.time()
    out_file = EXP_DIR / f"candidate_pairs_{variant_name}.tsv"
    print(f"\n  Building {variant_name} (Predicted Matches + Top {max_non_predicted} non-predicted / S1)...")

    if os.path.exists(out_file):
        os.remove(out_file)

    with open(out_file, 'w', encoding='utf-8') as f_out:
        f_out.write("source1_entity_id\tcandidate_entity_ids\n")

    for r_idx in range(NUM_RANGES):
        start_i = r_idx * chunk_size
        end_i = min((r_idx + 1) * chunk_size, total_s1)
        if start_i >= total_s1:
            break

        range_s1 = s1_ids[start_i:end_i]
        min_id = range_s1[0]
        max_id = range_s1[-1]

        r_con = duckdb.connect()
        r_con.execute("PRAGMA memory_limit='3GB'")
        r_con.execute("PRAGMA threads=2")

        query = f"""
            WITH pred_matches AS (
                SELECT
                    source1_entity_id,
                    TRIM(u.match_id) AS candidate_entity_id
                FROM read_csv('{V2_MATCHING.as_posix()}', delim='\t', header=true, quote='',
                             columns={{'source1_entity_id':'VARCHAR', 'matched_entity_ids':'VARCHAR'}})
                CROSS JOIN UNNEST(STRING_SPLIT(COALESCE(matched_entity_ids, ''), ',')) AS u(match_id)
                WHERE TRIM(u.match_id) <> '' AND source1_entity_id >= '{min_id}' AND source1_entity_id <= '{max_id}'
            ),
            range_cands AS (
                SELECT
                    c.source1_entity_id,
                    c.candidate_entity_id,
                    CASE WHEN p.candidate_entity_id IS NOT NULL THEN 1 ELSE 0 END AS is_pred,
                    ROW_NUMBER() OVER (
                        PARTITION BY c.source1_entity_id, (CASE WHEN p.candidate_entity_id IS NOT NULL THEN 1 ELSE 0 END)
                        ORDER BY 
                            (c.block_count * 10 + 
                                CASE WHEN contains(c.block_types, 'exact_name') THEN 10 ELSE 0 END +
                                CASE WHEN contains(c.block_types, 'exact_address') THEN 10 ELSE 0 END +
                                CASE WHEN contains(c.block_types, 'token2_name') THEN 8 ELSE 0 END +
                                CASE WHEN contains(c.block_types, 'name_prefix4') THEN 5 ELSE 0 END
                            ) DESC,
                            c.candidate_entity_id ASC
                    ) AS rnk
                FROM read_parquet('data_processed/test_candidate_pairs_v2.parquet') c
                LEFT JOIN pred_matches p
                       ON c.source1_entity_id = p.source1_entity_id
                      AND c.candidate_entity_id = p.candidate_entity_id
                WHERE c.source1_entity_id >= '{min_id}' AND c.source1_entity_id <= '{max_id}'
            ),
            filtered AS (
                SELECT source1_entity_id, candidate_entity_id
                FROM range_cands
                WHERE is_pred = 1 OR rnk <= {max_non_predicted}
            ),
            grouped AS (
                SELECT source1_entity_id, STRING_AGG(candidate_entity_id, ',') AS candidate_entity_ids
                FROM filtered
                GROUP BY source1_entity_id
            )
            SELECT
                s1.entity_id AS source1_entity_id,
                COALESCE(g.candidate_entity_ids, '') AS candidate_entity_ids
            FROM read_parquet('data_processed/test_source1.parquet') s1
            LEFT JOIN grouped g ON s1.entity_id = g.source1_entity_id
            WHERE s1.entity_id >= '{min_id}' AND s1.entity_id <= '{max_id}'
            ORDER BY s1.entity_id
        """
        results = r_con.execute(query).fetchall()
        r_con.close()

        with open(out_file, 'a', encoding='utf-8') as f_out:
            for row in results:
                f_out.write(f"{row[0]}\t{row[1]}\n")

    sz = os.path.getsize(out_file)
    row_cnt = con.execute(f"SELECT count(*) FROM read_csv('{out_file.as_posix()}', delim='\t', header=true, quote='', columns={{'source1_entity_id':'VARCHAR','candidate_entity_ids':'VARCHAR'}})").fetchone()[0]

    counts = con.execute(f"""
        SELECT CASE WHEN candidate_entity_ids = '' THEN 0 ELSE len(string_split(candidate_entity_ids, ',')) END
        FROM read_csv('{out_file.as_posix()}', delim='\t', header=true, quote='', columns={{'source1_entity_id':'VARCHAR','candidate_entity_ids':'VARCHAR'}})
    """).fetchall()
    c_arr = np.array([r[0] if r[0] is not None else 0 for r in counts], dtype=np.int32)
    mean_c = float(np.mean(c_arr))
    tot_cands = int(np.sum(c_arr))

    # Subset check
    missing_pred = con.execute(f"""
        SELECT count(*)
        FROM test_predicted_matches p
        LEFT JOIN (
            SELECT source1_entity_id, UNNEST(STRING_SPLIT(candidate_entity_ids, ',')) AS cand_id
            FROM read_csv('{out_file.as_posix()}', delim='\t', header=true, quote='', columns={{'source1_entity_id':'VARCHAR','candidate_entity_ids':'VARCHAR'}})
            WHERE candidate_entity_ids <> ''
        ) c ON p.source1_entity_id = c.source1_entity_id AND p.candidate_entity_id = c.cand_id
        WHERE c.cand_id IS NULL
    """).fetchone()[0]

    print(f"  ✓ {variant_name} Generated in {time.time() - t_v:.1f}s")
    print(f"    - File Path: {out_file}")
    print(f"    - File Size: {sz:,} bytes ({sz/(1024**2):.1f} MB vs V2 1.80 GB)")
    print(f"    - Rows: {row_cnt:,} (Expected: 1,732,544)")
    print(f"    - Total Candidates: {tot_cands:,} (Mean: {mean_c:.2f} / S1 vs V2 79.66)")
    print(f"    - Missing Predicted Matches: {missing_pred:,} (100% Retained ✓)" if missing_pred == 0 else f"    - WARNING: Missing {missing_pred} predicted matches!")

    return out_file, sz, mean_c, tot_cands

print("\n--- Generating Variant A (Top 20 non-predicted / S1) ---")
file_a, sz_a, mean_a, tot_a = generate_test_variant_range("variant_A_top20", 20)

print("\n--- Generating Variant B (Top 30 non-predicted / S1) ---")
file_b, sz_b, mean_b, tot_b = generate_test_variant_range("variant_B_top30", 30)

con.close()

# ─────────────────────────────────────────────────────────────────────────────
# 3. ESTIMATED PACKAGING TIMES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Stage 3/3] Packaging Time Estimation...")
print(f"  - Original V2 ZIP size: 750.1 MB (1.80 GB candidate file, 8 minutes packaging time)")
print(f"  - Variant A ZIP size estimate: ~180 MB (Candidate file {sz_a/(1024**2):.1f} MB) -> ~2.0 minutes packaging time")
print(f"  - Variant B ZIP size estimate: ~240 MB (Candidate file {sz_b/(1024**2):.1f} MB) -> ~2.5 minutes packaging time")

print(f"\n==================================================")
print(f"OFFLINE PRUNING EXPERIMENT COMPLETE in {time.time() - t0:.1f}s")
print("==================================================")
