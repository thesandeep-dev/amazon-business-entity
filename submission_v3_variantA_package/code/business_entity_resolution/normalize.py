import re
import unicodedata


LEGAL_SUFFIXES = [
    "private limited",
    "public limited",
    "limited",
    "incorporated",
    "corporation",
    "company",
    "co",
    "corp",
    "inc",
    "ltd",
    "llc",
    "pvt",
]


def normalize_text(value: str) -> str:
    if value is None:
        return ""

    value = str(value)

    # Unicode normalization
    value = unicodedata.normalize("NFKC", value)

    # Lowercase
    value = value.lower().strip()

    # Replace punctuation/symbols with spaces
    value = re.sub(r"[^a-z0-9]+", " ", value)

    # Collapse whitespace
    value = re.sub(r"\s+", " ", value).strip()

    return value


def normalize_name(value: str) -> str:
    text = normalize_text(value)

    # Remove common legal suffixes from the end.
    # Keep this conservative; raw_name is preserved elsewhere.
    for suffix in LEGAL_SUFFIXES:
        pattern = rf"\b{re.escape(suffix)}$"
        text = re.sub(pattern, "", text).strip()

    text = re.sub(r"\s+", " ", text)

    return text


def normalize_address(value: str) -> str:
    return normalize_text(value)


def name_tokens(value: str) -> list[str]:
    if not value:
        return []

    return value.split()


def numeric_tokens(value: str) -> list[str]:
    if not value:
        return []

    return re.findall(r"\d+", value)


def sorted_name(value: str) -> str:
    tokens = name_tokens(value)

    if not tokens:
        return ""

    return " ".join(sorted(set(tokens)))


def address_signature(value: str) -> str:
    nums = numeric_tokens(value)

    if not nums:
        return ""

    return "|".join(sorted(set(nums)))