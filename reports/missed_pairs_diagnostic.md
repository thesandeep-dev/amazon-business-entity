# Diagnostic Report: Missed True Matching Pairs Analysis

_Generated: 2026-09-26 14:54 IST_
_Saved under: `reports/missed_pairs_diagnostic.md` and `reports/missed_pairs_diagnostic.json`_

---

## 1. Summary of Current Blocking Recall

Evaluating on the held-out validation split (`hash(source1_entity_id) % 100 = 0`, representing 22,016 Source1 entities):

- **Total Ground Truth Match Pairs:** 76,121
- **Current Candidate Pair Hits:** 45,134 (**59.29% candidate recall**)
- **Missed True Pairs:** **30,987** (**40.71% candidate loss**)

### Breakdown by Candidate Source

| Source | Missed True Pairs | Share of Missed |
|---|---:|---:|
| **Source2 (S2)** | 14,795 | 47.74% |
| **Source3 (S3)** | 16,192 | 52.26% |
| **Total** | **30,987** | **100.00%** |

---

## 2. Field Availability & Match Characteristics (Missed Pairs)

Analyzing attribute presence and string properties across all **30,987 missed pairs**:

| Characteristic | Count | Percentage | Note |
|---|---:|---:|---|
| **Same Country** | 30,987 | 100.0% | All missed pairs share exact normalized country |
| **Both have non-empty name** | 26,376 | 85.1% | 14.9% missing name in source or target |
| **Both have non-empty address** | 28,452 | 91.8% | 8.2% missing address |
| **Both have numeric tokens** | 23,545 | 76.0% | Embedded zip codes or street numbers |
| **Name token overlap $\ge 1$** | 21,033 | 67.9% | Share at least one token in business name |
| **Name token overlap $\ge 2$** | 19,213 | 62.0% | Share at least two tokens in business name |
| **Address token overlap $\ge 1$** | 28,443 | 91.8% | Share street name / city / region token |
| **Numeric token overlap $\ge 1$** | 19,271 | 62.2% | Exact match on house number or postal code |
| **Same name first token** | 12,770 | 41.2% | Missed because address number differed or block cap > 100 |
| **Same address first number** | 12,599 | 40.7% | Missed because first name token differed |

---

## 3. String Similarity Distributions (Missed Pairs)

For the missed pairs, fuzzy and token-level similarity statistics demonstrate strong residual signal:

- **Mean RapidFuzz Name Ratio:** 66.10
- **Mean RapidFuzz Token Sort Ratio:** 66.51
- **Mean RapidFuzz Token Set Ratio:** **72.72**
- **Pairs with `token_set_ratio` $\ge 70$:** 21,618 (**69.8%** of missed pairs)
- **Pairs with `token_set_ratio` $\ge 80$:** 20,147 (**65.0%** of missed pairs)

> [!NOTE]
> The high `token_set_ratio` (72.72) indicates that word re-ordering and corporate suffixes (e.g. "LLC", "Inc", "GmbH") are the primary reasons `exact_name` and `name_number` blocking missed these entities.

---

## 4. Evaluation of Proposed Recovery Blocking Rules

We evaluated 5 proposed blocking rules on the 1% validation set (`hash(source1_entity_id) % 100 = 0`), measuring both **added candidate pairs** and **recovered true matches**:

| Proposed Rule | Key Logic | Added Val Candidates | Recovered True Matches | % of Missed Recovered | Yield Ratio (Matches/Cands) |
|---|---|---:|---:|---:|---:|
| **Rule 1: `token2_name`** | `country + name_token[1] + name_token[2]` | 401,833 | **7,053** | **22.76%** | **1.755%** |
| **Rule 2: `numeric_tokens`** | `country + array_to_string(numeric_tokens) + left(name,1)` | 257,378 | **2,462** | **7.95%** | **0.957%** |
| **Rule 3: `same_addr_num_name_prefix2`** | `country + address_first_number + left(name,2)` | 332,686 | **2,358** | **7.61%** | **0.709%** |
| **Rule 4: `name_prefix3_addr_num`** | `country + left(name,3) + address_first_number` | 212,454 | **2,333** | **7.53%** | **1.098%** |
| **Rule 5: `name_prefix4`** | `country + left(name,4)` | 113,465 | **1,943** | **6.27%** | **1.712%** |

### Projected Candidate Pair Growth (Full Dataset Scale, 100x)

- **Current Full Train Candidates:** 38,959,191
- **Current Full Test Candidates:** 33,031,696
- **Adding Rule 1 (`token2_name`):** Projected +40M candidates (+100%).
- **Adding Rule 4 (`name_prefix3_addr_num`):** Projected +21M candidates (+55%).
- **Adding Rule 5 (`name_prefix4`):** Projected +11M candidates (+30%).

---

## 5. Artifact Verification & Confirmation

- **Diagnostic JSON:** `reports/missed_pairs_diagnostic.json`
- **Diagnostic Markdown:** `reports/missed_pairs_diagnostic.md`
- **Preserved Artifacts:** No changes were made to existing models (`models/baseline_lgbm.txt`), threshold configuration (`models/baseline_threshold.json`), baseline candidate files (`data_processed/*.parquet`), or blocking scripts.
