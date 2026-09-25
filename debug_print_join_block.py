from pathlib import Path
text = Path(r'c:\AmazonML2026\student_resource\src\train_baseline.py').read_text(encoding='utf-8')
start = text.index("LEFT JOIN read_csv(")
end = text.index("        INNER JOIN read_parquet(", start)
print(repr(text[start:end]))
