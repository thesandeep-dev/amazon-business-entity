# Validation-Only Candidate Generation & Scoring Experiment

_Generated: 2026-09-26 15:02 IST_  
_Saved under: `reports/validation_blocking_experiment.md` and `reports/validation_blocking_experiment.json`_

---

## 1. Executive Summary

- **Total Execution Time:** 306.06 seconds (~5 min 6 s)
- **Validation Population:** All 22,016 held-out Source1 entities (`hash(source1_entity_id) % 100 = 0`), including zero-candidate entities.
- **Candidate Pair Growth:** 387,045 (Baseline) $\rightarrow$ **1,112,423** (Experimental) (**+725,378 candidates**, +187.4% increase).
- **Candidate Recall Boost:** Candidate recall increased from **59.29% to 70.63%** (**+11.34% boost**, recovering **+8,631 unique true matches**).
- **Macro F0.5 Impact:** Scoring the expanded candidate pool with the existing `models/baseline_lgbm.txt` yields a best Macro F0.5 of **0.501930** (at threshold 0.50) compared to the baseline's **0.564513** (at threshold 0.25).
- **Key Insight:** Adding `token2_name` and `name_prefix4` successfully breaks through the blocking recall wall (+11.34% true matches retrieved). However, because the baseline model was trained exclusively on narrow candidates, its precision drops when evaluating 2.8x more candidate pairs without retraining or stronger string similarity features.

---

## 2. Incremental Candidates, Overlap, & Block-Cap Impact

### Candidate Count & Ground Truth Hits Breakdown

| Candidate Source / Rule | Candidate Pairs | Ground Truth Matches Hit | Candidate Recall |
|---|---:|---:|---:|
| **Baseline Alone** | 387,045 | 45,134 | 59.29% |
| **Rule 1 (`token2_name`) Alone** | 556,074 | 37,118 | 48.76% |
| **Rule 2 (`name_prefix4`) Alone** | 313,347 | 11,512 | 15.12% |
| **Overlap (`Rule 1` $\cap$ `Rule 2`)** | **45,011** | **8,592** | 11.29% |
| **Combined Deduplicated Experimental Total** | **1,112,423** | **53,765** | **70.63%** |
| **Incremental Delta over Baseline** | **+725,378** | **+8,631** | **+11.34%** |

---

### Block-Size Cap Impact Analysis (`MAX_BLOCK_SIZE = 100`)

True matches lost because the block size in the target dataset exceeded 100:

| Rule | Target Source | Matches Lost to Cap (>100 block size) | Explanation |
|---|---|---:|---|
| **Rule 1 (`token2_name`)** | S2 | 2,269 | Common 2-token names |
| **Rule 1 (`token2_name`)** | S3 | 2,296 | Common 2-token names |
| **Rule 2 (`name_prefix4`)** | S2 | 22,527 | Broad 4-letter prefixes (e.g. `usa|auto`, `usa|comp`) |
| **Rule 2 (`name_prefix4`)** | S3 | 24,189 | Broad 4-letter prefixes |

> [!WARNING]
> For `name_prefix4`, 46,716 match pairs fell on block keys with $>100$ entities and were dropped by the block cap. `name_prefix4` requires a tighter key (such as `prefix4 + address_first_number`) or an adaptive cap to avoid dropping valid matches while controlling candidate explosion.

---

## 3. Experimental Feature Generation & Macro F0.5 Threshold Sweep

Features were generated for all **1,112,423 candidate pairs** using the exact 17-feature SQL logic and scored with `models/baseline_lgbm.txt`. Evaluation was conducted across all **22,016 validation Source1 entities**:

| Threshold | Macro F0.5 | Micro Precision | Micro Recall | Predicted Pairs | True Positives | Delta Macro F0.5 vs Baseline |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.359596 | 0.1182 | 0.6591 | 424,639 | 50,173 | -0.204917 |
| 0.25 | 0.382374 | 0.1348 | 0.6447 | 363,990 | 49,077 | -0.182139 |
| 0.30 | 0.405125 | 0.1533 | 0.6316 | 313,681 | 48,080 | -0.159388 |
| 0.35 | 0.432573 | 0.1760 | 0.6171 | 266,823 | 46,971 | -0.131940 |
| **0.50** | **0.501930** | **0.2441** | **0.5780** | **180,251** | **43,997** | **-0.062582** |

---

## 4. Full Baseline vs. Experimental Comparison

| Metric | Baseline | Experimental | Delta |
|---|---:|---:|---:|
| **Validation Candidate Pairs** | 387,045 | 1,112,423 | +725,378 (+187.4%) |
| **Candidate Recall** | 59.29% | **70.63%** | **+11.34%** |
| **Unique Ground Truth Matches Hit** | 45,134 | **53,765** | **+8,631** |
| **Best Macro F0.5** | **0.564513** (@ 0.25) | 0.501930 (@ 0.50) | -0.062582 |
| **Precision @ Best F0.5 Threshold** | 50.82% | 24.41% | -26.41% |
| **Recall @ Best F0.5 Threshold** | 48.28% | 57.80% | +9.52% |

---

## 5. Artifact Verification & Confirmation

- **Saved Reports:**
  - `reports/validation_blocking_experiment.json`
  - `reports/validation_blocking_experiment.md`
- **Baseline Integrity Preserved:** Production blocking rules (`src/blocking.py`), trained model (`models/baseline_lgbm.txt`), baseline threshold JSON (`models/baseline_threshold.json`), baseline candidate parquets, and test files remain untouched.
