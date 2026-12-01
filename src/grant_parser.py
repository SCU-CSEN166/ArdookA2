import csv
import io
from pathlib import Path
import re

import pandas as pd

FIELDS = ("grant_id", "program", "type", "amount_benefit", "core_requirements",
          "official_source")
ALIASES = {
    "grant_id": ["grant id", "id", "#", "no", "number", "priority / deadline order"],
    "program": ["program", "grant", "grant name", "program name", "name", "title",
                "opportunity", "opportunity name"],
    "type": ["type", "program type", "grant type", "category", "kind"],
    "amount_benefit": ["amount / benefit", "amount", "benefit", "award", "funding",
                       "award amount", "prize", "prize and benefits"],
    "core_requirements": ["core requirements", "requirements", "eligibility",
                          "eligibility criteria", "criteria", "description", "details",
                          "summary", "about", "who can apply", "who is eligible"],
    "official_source": ["official source", "source", "url", "link", "website"],
}


def _key(header) -> str:
    return re.sub(r"[^a-z0-9#]", "", str(header).lower())


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix not in (".xlsx", ".xlsm", ".xls", ".csv", ".tsv", ".txt", ""):
        raise ValueError(f"{suffix} files aren't supported. Upload a .csv, .tsv or .xlsx file.")
    if not data.strip():
        raise ValueError("This file is empty.")
    if suffix in (".xlsx", ".xlsm", ".xls"):
        try:
            return pd.read_excel(io.BytesIO(data), sheet_name=0, dtype=str, keep_default_na=False)
        except Exception as error:
            raise ValueError("This Excel file couldn't be opened. Re-save it as .xlsx or .csv "
                             "and try again.") from error
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    try:
        delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = "\t" if suffix == ".tsv" else ","
    try:
        return pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)
    except Exception as error:
        raise ValueError("This file couldn't be read as a table. Check that it has a header "
                         "row and one grant per row.") from error


def normalize_grants(raw: pd.DataFrame) -> pd.DataFrame:
    by_key = {}
    for column in raw.columns:
        by_key.setdefault(_key(column), column)
    mapping = {}
    for field, names in ALIASES.items():
        for name in names:
            column = by_key.get(_key(name))
            if column is not None and column not in mapping.values():
                mapping[field] = column
                break
    if "program" not in mapping and "core_requirements" not in mapping:
        raise ValueError("No grant name or eligibility column found. Add a column like "
                         "\"Program\" or \"Core Requirements\". This file has: "
                         + ", ".join(map(str, raw.columns)))

    grants = pd.DataFrame({field: raw[mapping[field]] if field in mapping else ""
                           for field in FIELDS})
    for field in FIELDS:
        grants[field] = (grants[field].fillna("").astype(str)
                         .str.replace(r"\s+", " ", regex=True).str.strip())
    grants = grants[(grants[list(FIELDS[1:])] != "").any(axis=1)].reset_index(drop=True)
    if grants.empty:
        raise ValueError("This file has headers but no grant rows.")

    numbers = pd.Series(range(1, len(grants) + 1), dtype=str)
    grants["grant_id"] = grants["grant_id"].where(grants["grant_id"] != "", numbers)
    grants["grant_id"] = grants["grant_id"].str.replace(r"\.0$", "", regex=True)
    grants["program"] = grants["program"].where(grants["program"] != "", "Grant " + numbers)
    return grants


def parse_grant_file(data: bytes, filename: str) -> pd.DataFrame:
    return normalize_grants(read_table(data, filename))


LABELLED_LINE = re.compile(r"^\s*([A-Za-z][A-Za-z /&()'-]{1,40}?)\s*:\s*(.+)$")
FIELD_BY_LABEL = {_key(name): field for field, names in ALIASES.items() for name in names}
# Dates and status are not eligibility; left in the text they dilute the topic match.
IGNORED_LABELS = {_key(label) for label in ("deadline", "closing date", "status", "current status",
                                            "current status (as last reported)", "organisation",
                                            "organization")}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def grant_from_text(text: str, name: str = "") -> pd.DataFrame:
    """One grant from pasted text; "Label: value" lines go to the same fields a table row would."""
    if not _clean(text):
        raise ValueError("Grant description is empty")
    fields = {field: [] for field in FIELDS}
    other = []
    for line in text.splitlines():
        labelled = LABELLED_LINE.match(line)
        label = _key(labelled[1]) if labelled else None
        if label in FIELD_BY_LABEL:
            fields[FIELD_BY_LABEL[label]].append(labelled[2])
        elif label not in IGNORED_LABELS and line.strip():
            other.append(line)
    if not any(fields[field] for field in FIELDS[1:]):  # plain text: the whole paste is the grant
        collapsed = _clean(text)
        return pd.DataFrame([{"grant_id": "1",
                              "program": name.strip() or collapsed[:60] + ("..." if len(collapsed) > 60 else ""),
                              "type": "", "amount_benefit": "", "core_requirements": collapsed,
                              "official_source": ""}])
    if not fields["program"] and not name.strip() and other:
        fields["program"].append(other.pop(0))  # a title line with no label
    row = {field: _clean(" ".join(values)) for field, values in fields.items()}
    row["program"] = name.strip() or row["program"] or "Grant 1"
    row["core_requirements"] = _clean(" ".join(fields["core_requirements"] + other))
    row["grant_id"] = "1"
    return pd.DataFrame([row])
