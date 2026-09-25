from pathlib import Path
path = Path(r'c:\AmazonML2026\student_resource\src\train_baseline.py')
text = path.read_text(encoding='utf-8')
old = """LEFT JOIN read_csv(
            '{GROUND_TRUTH.as_posix()}',
            delim='\\t',
            header=true
        ) g
            ON c.source1_entity_id =
               g.source1_entity_id

        LEFT JOIN LATERAL (
            SELECT
                TRIM(u.match_id) AS matched_entity_id
            FROM UNNEST(
                STRING_SPLIT(
                    COALESCE(g.matched_entity_ids, ''),
                    ','
                )
            ) AS u(match_id)
            WHERE TRIM(u.match_id) =
                  c.candidate_entity_id
            LIMIT 1
        ) t
            ON TRUE

"""
new = """LEFT JOIN truth_lookup t
            ON c.source1_entity_id =
               t.source1_entity_id
           AND c.candidate_entity_id =
               t.matched_entity_id

"""
if old not in text:
    raise SystemExit('old block not found')
path.write_text(text.replace(old, new), encoding='utf-8')
print('patched join block')
