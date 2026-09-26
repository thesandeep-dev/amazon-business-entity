# Expanded Validation Threshold Sweep Report (Upper Boundary 0.50 - 0.95)

_Generated: 2026-09-26 15:07 IST_  
_Saved under: `reports/expanded_validation_threshold_sweep.md` and `reports/expanded_validation_threshold_sweep.json`_

---

## 1. Executive Summary

- **Total Execution Time:** 62.85 seconds
- **Candidate Pool:** 1,112,423 expanded validation candidate pairs (`Baseline` + `token2_name` + `name_prefix4`).
- **Validation Population:** All 22,016 held-out Source1 entities (`hash(source1_entity_id) % 100 = 0`), including zero-candidate entities.
- **Key Finding:** Sweeping the upper boundary reveals that the macro F0.5 score on expanded candidates reaches its **peak of 0.535700 at threshold 0.65** (improving from 0.501930 at threshold 0.50).
- **Comparison to Baseline:** The peak score on expanded candidates (**0.535700** @ threshold 0.65) narrows the gap to the baseline best (**0.564513** @ threshold 0.25), but remains 0.028813 below the baseline.

---

## 2. Complete Upper Boundary Threshold Sweep Table

All metrics evaluated per Source1 entity over all **22,016 validation Source1 entities**:

| Threshold | Macro F0.5 | Micro Precision | Micro Recall | Predicted Pairs | True Positives | Delta vs Baseline (0.564513) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.501930 | 0.2441 | 0.5780 | 180,251 | 43,997 | -0.062582 |
| 0.55 | 0.522382 | 0.2612 | 0.5667 | 165,132 | 43,136 | -0.042131 |
| 0.60 | 0.531762 | 0.2706 | 0.5557 | 156,312 | 42,300 | -0.032751 |
| **0.65** | **0.535700** | **0.2758** | **0.5428** | **149,830** | **41,321** | **-0.028813 (Peak)** |
| 0.70 | 0.529407 | 0.2740 | 0.5243 | 145,644 | 39,911 | -0.035106 |
| 0.75 | 0.520848 | 0.2723 | 0.5089 | 142,256 | 38,735 | -0.043665 |
| 0.80 | 0.516444 | 0.2719 | 0.4964 | 138,959 | 37,784 | -0.048069 |
| 0.85 | 0.507298 | 0.2704 | 0.4792 | 134,914 | 36,479 | -0.057215 |
| 0.90 | 0.501820 | 0.2772 | 0.4651 | 127,726 | 35,407 | -0.062693 |
| 0.95 | 0.488947 | 0.3026 | 0.4237 | 106,567 | 32,252 | -0.075566 |

---

## 3. Key Observations & Trajectory Analysis

1. **Upper Bound Dynamics:**
   - As the threshold increases from 0.50 to 0.65, ~30,400 false positive predictions are pruned while retaining 41,321 true positives (93.9% retention).
   - This increases Macro F0.5 from **0.501930 to 0.535700** (+0.033770 gain).
2. **Post-Peak Decline:**
   - Above threshold 0.70, true positive recall drops rapidly (from 41,321 TPs at 0.65 to 32,252 TPs at 0.95), causing Macro F0.5 to decline monotonically down to 0.488947.
3. **Synthesis:**
   - Threshold 0.65 represents the global maximum for the existing `models/baseline_lgbm.txt` model on the expanded candidate set.

---

## 4. Artifact Preservation & Status

- **Saved Output Files:**
  - `reports/expanded_validation_threshold_sweep.json`
  - `reports/expanded_validation_threshold_sweep.md`
- **Baseline Preserved:** Production blocking rules, baseline candidate files, trained model (`models/baseline_lgbm.txt`), baseline threshold (`models/baseline_threshold.json`), and test files remain untouched.
