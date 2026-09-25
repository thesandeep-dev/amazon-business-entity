from pathlib import Path


def count_rows(path: Path) -> int:
    """Count data rows without loading the full file into RAM."""
    with path.open("rb") as f:
        lines = 0
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            lines += chunk.count(b"\n")

    return max(0, lines - 1)


def main() -> None:
    files = [
        Path("dataset/train/train_source1.tsv"),
        Path("dataset/train/train_source2.tsv"),
        Path("dataset/train/train_source3.tsv"),
        Path("dataset/train/train_ground_truth.tsv"),
        Path("dataset/test/test_source1.tsv"),
        Path("dataset/test/test_source2.tsv"),
        Path("dataset/test/test_source3.tsv"),
    ]

    print("=" * 90)
    print("AMAZON ML CHALLENGE 2026 - DATASET INSPECTION")
    print("=" * 90)

    for path in files:
        if not path.exists():
            print(f"\nMISSING: {path}")
            continue

        size_mb = path.stat().st_size / (1024 * 1024)
        rows = count_rows(path)

        print(
            f"{path.name:28} "
            f"{size_mb:10.2f} MB   "
            f"{rows:,} data rows"
        )


if __name__ == "__main__":
    main()
