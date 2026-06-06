import json
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

PARENT_DIR = Path(__file__).resolve().parent
ASSIGNMENTS_CSV = PARENT_DIR / "study1_assignments_rows.csv"
RESPONSES_CSV = PARENT_DIR / "study1_responses_rows.csv"
OUTPUT_JSON = PARENT_DIR / "study1_summary_other.json"

MEASURES = ["recognizability", "distraction", "abruptness", "interruption"]
TEXT_FIELDS = {
    "conceptual_mapping": "conceptual_mapping_responses",
    "elicited_reaction": "elicited_reaction_responses",
    "task_feedback": "task_feedback_responses",
}


def normalize_native_tongue(value):
    """Collapse capitalisation/minor misspellings of "English" onto "English"."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    if SequenceMatcher(None, text.lower(), "english").ratio() >= 0.8:
        return "English"
    return text


def stats_block(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {k: None for k in ("mean", "min", "max", "variance", "std_dev")}
    return {
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "variance": float(values.var(ddof=1)) if len(values) > 1 else 0.0,
        "std_dev": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def ordinal_counts(series, max_value):
    """Count data items in each ordinal category from 1 to max_value.

    Implements the (ORD-X) marker from the spec; missing values are ignored.
    """
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {category: int((values == category).sum())
            for category in range(1, max_value + 1)}


def metric_block(series, ordinal_max=None):
    """A (DESCR) statistics block, plus (ORD-X) category counts when asked."""
    block = stats_block(series)
    if ordinal_max is not None:
        block["category_counts"] = ordinal_counts(series, ordinal_max)
    return block


def clean_text_list(series):
    out = []
    for item in series:
        if item is None or (isinstance(item, float) and np.isnan(item)):
            continue
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def main():
    assignments = pd.read_csv(ASSIGNMENTS_CSV, dtype=str)
    responses = pd.read_csv(RESPONSES_CSV, dtype=str)

    merged = responses.merge(
        assignments[["participant_prolific_id", "assigned_sound_cue"]],
        on="participant_prolific_id",
        how="left",
    )

    result = {}

    # Demographics across all responses.
    result["age_counts"] = (
        merged["age"].fillna("(missing)").value_counts().sort_index().to_dict()
    )
    result["gender_counts"] = (
        merged["gender"].fillna("(missing)").value_counts().sort_index().to_dict()
    )

    native_counts = {}
    for raw in merged["native_tongue"]:
        norm = normalize_native_tongue(raw)
        if norm is None:
            norm = "(missing)"
        native_counts[norm] = native_counts.get(norm, 0) + 1
    result["native_language_counts"] = dict(
        sorted(native_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    # Per sound cue.
    cues = sorted(assignments["assigned_sound_cue"].dropna().unique())
    per_cue = {}
    for cue in cues:
        rows = merged[merged["assigned_sound_cue"] == cue]
        entry = {"num_participants": int(len(rows))}
        for measure in MEASURES:
            entry[measure] = metric_block(rows[measure], ordinal_max=5)
        for col, key in TEXT_FIELDS.items():
            entry[key] = clean_text_list(rows[col])
        per_cue[cue] = entry
    result["sound_cues"] = per_cue

    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    print(f"Wrote {OUTPUT_JSON.name}")

    # Median completion time (completed_at - created_at), missing items ignored.
    created = pd.to_datetime(merged["created_at"], utc=True, errors="coerce")
    completed = pd.to_datetime(merged["completed_at"], utc=True, errors="coerce")
    median_duration = (completed - created).median()
    minutes, seconds = divmod(round(median_duration.total_seconds()), 60)
    print(f"Median completion time: {minutes}m {seconds}s")


if __name__ == "__main__":
    # 5 Removed Responses:
    # ====================
    # 696a9773a84c5f9d4a930874,cue_15
    # 6982646c3c956bfb96e411be,cue_10
    # 69a6d5a40d452f010847cbb3,cue_07
    # 69e142b895d9393cd23ec58d,cue_06
    # 69f938d4d5bd55e66f88f331,cue_04

    main()
