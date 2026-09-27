from pathlib import Path
import os

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("DATASET_DIR", ROOT / "dataset"))

INPUT_FILES = {
    "train_source1": DATASET_DIR / "train" / "train_source1.tsv",
    "train_source2": DATASET_DIR / "train" / "train_source2.tsv",
    "train_source3": DATASET_DIR / "train" / "train_source3.tsv",
    "test_source1": DATASET_DIR / "test" / "test_source1.tsv",
    "test_source2": DATASET_DIR / "test" / "test_source2.tsv",
    "test_source3": DATASET_DIR / "test" / "test_source3.tsv",
}


OUTPUT_DIR = ROOT / "data_processed"


def normalize_expr(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .cast(pl.Utf8)
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9]+", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def prepare_file(name: str, path: Path) -> None:
    output_path = OUTPUT_DIR / f"{name}.parquet"

    print(f"\nPreparing: {name}")
    print(f"Input:  {path}")
    print(f"Output: {output_path}")

    if output_path.exists():
        print("Already exists. Skipping.")
        return

    lf = pl.scan_csv(
        path,
        separator="\t",
        infer_schema_length=10000,
        ignore_errors=False,
        null_values=[""],
    )

    lf = lf.with_columns(
        normalize_expr("business_name").alias("normalized_name"),
        normalize_expr("business_address").alias("normalized_address"),
        pl.col("country")
        .cast(pl.Utf8)
        .fill_null("")
        .str.to_lowercase()
        .str.strip_chars()
        .alias("country_normalized"),
    )

    lf = lf.with_columns(
        pl.col("normalized_name")
        .str.extract_all(r"\b[a-z0-9]+\b")
        .alias("name_tokens"),

        pl.col("normalized_address")
        .str.extract_all(r"\b[a-z0-9]+\b")
        .alias("address_tokens"),

        pl.col("normalized_address")
        .str.extract_all(r"\d+")
        .alias("numeric_tokens"),

        pl.col("normalized_name")
        .str.extract(r"^([a-z0-9]+)", 1)
        .fill_null("")
        .alias("name_first_token"),

        pl.col("normalized_address")
        .str.extract(r"(\d+)", 1)
        .fill_null("")
        .alias("address_first_number"),
    )

    lf.sink_parquet(
        output_path,
        compression="zstd",
    )

    print("DONE")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, path in INPUT_FILES.items():
        prepare_file(name, path)


if __name__ == "__main__":
    main()