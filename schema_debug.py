import duckdb
from pathlib import Path

ROOT = Path(r'c:\AmazonML2026\student_resource')
con = duckdb.connect()
print('candidate columns', con.execute("DESCRIBE SELECT * FROM read_parquet(?) LIMIT 1", [str(ROOT / 'data_processed' / 'train_candidate_pairs.parquet')]).fetchall())
print('ground truth columns', con.execute("DESCRIBE SELECT * FROM read_csv(?, delim='\\t', header=true) LIMIT 1", [str(ROOT / 'dataset' / 'train' / 'train_ground_truth.tsv')]).fetchall())
print('s1 columns', con.execute("DESCRIBE SELECT * FROM read_parquet(?) LIMIT 1", [str(ROOT / 'data_processed' / 'train_source1.parquet')]).fetchall())
print('s2 columns', con.execute("DESCRIBE SELECT * FROM read_parquet(?) LIMIT 1", [str(ROOT / 'data_processed' / 'train_source2.parquet')]).fetchall())
print('s3 columns', con.execute("DESCRIBE SELECT * FROM read_parquet(?) LIMIT 1", [str(ROOT / 'data_processed' / 'train_source3.parquet')]).fetchall())
