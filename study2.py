import json
from pathlib import Path

import numpy as np
import pandas as pd

from study1 import clean_text_list, metric_block, normalize_native_tongue

# --- File paths ----------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RESPONSES_IN = BASE_DIR / "study2_responses_rows_noaddedcols.csv"
ASSIGNMENTS_IN = BASE_DIR / "study2_assignments_rows.csv"
RESPONSES_OUT = BASE_DIR / "study2_responses_rows.csv"
SUMMARY_OUT = BASE_DIR / "study2_summary_other.json"

# --- Answer keys for the 15 recall multiple-choice questions, by topic ---
ANSWER_KEYS = {
    "ne":  {1: "D", 2: "C", 3: "A", 4: "B", 5: "D", 6: "A", 7: "B", 8: "C",
            9: "B", 10: "A", 11: "D", 12: "A", 13: "C", 14: "D", 15: "C"},
    "cpr": {1: "B", 2: "C", 3: "D", 4: "C", 5: "C", 6: "A", 7: "D", 8: "A",
            9: "B", 10: "B", 11: "C", 12: "C", 13: "A", 14: "D", 15: "B"},
    "gmo": {1: "B", 2: "C", 3: "D", 4: "B", 5: "C", 6: "C", 7: "A", 8: "B",
            9: "D", 10: "B", 11: "C", 12: "D", 13: "A", 14: "B", 15: "C"},
}

# --- Recall questions grouped by the podcast stage they cover, by topic --
RECALL_STAGES = {
    "ne":  {"early": [1, 2, 3],
            "middle": [4, 5, 6, 7, 8, 9, 10, 11],
            "late": [12, 13, 14, 15]},
    "cpr": {"early": [1, 2, 3, 4, 5],
            "middle": [6, 7, 8, 9, 10],
            "late": [11, 12, 13, 14, 15]},
    "gmo": {"early": [1, 2, 3, 4],
            "middle": [5, 6, 7, 8, 9, 10, 11],
            "late": [12, 13, 14, 15]},
}

# Scale-items that are reverse-scored, and the constant used to flip them.
NFC_REVERSE_ITEMS = {3, 4}           # 5-point Likert -> reversed value = 6 - x
NFC_REVERSE_CONST = 6
IHS_REVERSE_ITEMS = {5, 6, 7, 8, 9}  # 9-point Likert -> reversed value = 10 - x
IHS_REVERSE_CONST = 10

# The columns this script appends.
ADDED_COLS = [
    "condition", "topic", "sound_cue", "attitude_strength", "nfc_score",
    "ihs_score", "recall_count", "recall_early", "recall_middle", "recall_late",
]


def parse_podcast_file(url):
    """Return (topic, sound_cue) parsed from a podcast file URL.

    File names look like 'enclosing_cpr_13.m4a' (condition_topic_soundcue) or
    'without_cpr.m4a' (the 'without' condition has no sound cue).
    """
    if pd.isna(url):
        return pd.NA, pd.NA
    stem = str(url).rsplit("/", 1)[-1].removesuffix(".m4a")
    parts = stem.split("_")
    topic = parts[1] if len(parts) > 1 else pd.NA
    sound_cue = parts[2] if len(parts) > 2 else pd.NA
    return topic, sound_cue


def mean_with_reverse(df, prefix, count, reverse_items, reverse_const):
    """Mean of scale-items, with reverse-scoring as specified."""
    scored = pd.DataFrame(index=df.index)
    for i in range(1, count + 1):
        values = df[f"{prefix}{i}"]
        if i in reverse_items:
            values = reverse_const - values
        scored[f"{prefix}{i}"] = values
    return scored.mean(axis=1).round(3)


def score_recall(row):
    """Compute recall_count and the early/middle/late recall proportions."""
    topic = row["topic"]
    if topic not in ANSWER_KEYS:
        return pd.Series({col: pd.NA for col in
                          ["recall_count", "recall_early", "recall_middle", "recall_late"]})

    key = ANSWER_KEYS[topic]
    is_correct = {}
    for i in range(1, 16):
        given = row[f"recall_q{i}"]
        given = str(given).strip().upper() if pd.notna(given) else None
        is_correct[i] = given == key[i]

    stages = RECALL_STAGES[topic]
    return pd.Series({
        "recall_count": sum(is_correct.values()),
        "recall_early": round(sum(is_correct[q] for q in stages["early"]) / len(stages["early"]), 3),
        "recall_middle": round(sum(is_correct[q] for q in stages["middle"]) / len(stages["middle"]), 3),
        "recall_late": round(sum(is_correct[q] for q in stages["late"]) / len(stages["late"]), 3),
    })


def main():
    responses = pd.read_csv(RESPONSES_IN)
    assignments = pd.read_csv(ASSIGNMENTS_IN)

    # condition: taken from the matching Prolific ID in the assignments table.
    # podcast_file_url is brought along only to derive topic/sound_cue below.
    responses = responses.merge(
        assignments[["participant_prolific_id", "assigned_condition", "podcast_file_url"]],
        on="participant_prolific_id",
        how="left",
        validate="1:1",
    ).rename(columns={"assigned_condition": "condition"})

    # topic & sound_cue: parsed from the assigned podcast file name.
    responses[["topic", "sound_cue"]] = responses["podcast_file_url"].apply(
        lambda url: pd.Series(parse_podcast_file(url))
    )

    # attitude_strength: mean of the three attitude components.
    responses["attitude_strength"] = responses[
        ["attitude_importance", "attitude_elaboration", "attitude_moralization"]
    ].mean(axis=1).round(3)

    # nfc_score & ihs_score: means of their scale-items, with reverse-scoring.
    responses["nfc_score"] = mean_with_reverse(
        responses, "nfc_q", 6, NFC_REVERSE_ITEMS, NFC_REVERSE_CONST)
    responses["ihs_score"] = mean_with_reverse(
        responses, "ihs_q", 12, IHS_REVERSE_ITEMS, IHS_REVERSE_CONST)

    # recall_count and the staged recall proportions.
    responses[["recall_count", "recall_early", "recall_middle", "recall_late"]] = responses.apply(score_recall, axis=1)

    # Keep the original columns, then append the added columns in spec order;
    # drop podcast_file_url, which was only a helper for topic/sound_cue.
    original_cols = [c for c in responses.columns
                     if c not in ADDED_COLS and c != "podcast_file_url"]
    responses = responses[original_cols + ADDED_COLS]

    responses["recall_count"] = responses["recall_count"].astype("Int64")
    responses["recognition_freq"] = responses["recognition_freq"].astype("Int64")
    responses["acclimate_trend"] = responses["acclimate_trend"].astype("Int64")
    responses["recognizability"] = responses["recognizability"].astype("Int64")
    responses["distraction"] = responses["distraction"].astype("Int64")
    responses["abruptness"] = responses["abruptness"].astype("Int64")
    responses["interruption"] = responses["interruption"].astype("Int64")
    responses["attention_check_eval"] = responses["attention_check_eval"].astype("Int64")

    responses.to_csv(RESPONSES_OUT, index=False)
    print(f"Wrote {len(responses)} rows to {RESPONSES_OUT.name}")
    if responses["condition"].isna().any():
        print(f"  warning: {responses['condition'].isna().sum()} row(s) had no "
              f"matching assignment")


# --- JSON aggregation ----------------------------------------------------
# The helpers below cover study-2-specific markers.

def jsonable(value):
    """Convert a pandas/numpy scalar into a plain JSON-serialisable value."""
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def count_boolean(series, target):
    """Count rows whose boolean value equals target (missing values ignored)."""
    total = 0
    for value in series:
        if pd.isna(value):
            continue
        truth = value.strip().lower() == "true" if isinstance(value, str) else bool(value)
        if truth == target:
            total += 1
    return total


def responses_with_cue(subset, column):
    """Non-empty text responses, each suffixed with its sound_cue via ' — '."""
    entries = []
    for _, row in subset.iterrows():
        text = row[column]
        if pd.isna(text) or not str(text).strip():
            continue
        text = str(text).strip()
        cue = row["sound_cue"]
        if pd.notna(cue) and str(cue).strip():
            text = f"{text} — {str(cue).strip()}"
        entries.append(text)
    return entries


def rationales_with_context(subset, column):
    """Each non-empty rationale paired with topic_familiarity, prior_stance and
    attitude_strength, assembled into a list of 4."""
    entries = []
    for _, row in subset.iterrows():
        text = row[column]
        if pd.isna(text) or not str(text).strip():
            continue
        entries.append([
            str(text).strip(),
            jsonable(row["topic_familiarity"]),
            jsonable(row["prior_stance"]),
            jsonable(row["attitude_strength"]),
        ])
    return entries


def aggregate_summary():
    """Aggregate study2_responses_rows.csv into study2_summary.json."""
    # sound_cue is kept as text so cues like "03" do not lose their leading 0.
    df = pd.read_csv(RESPONSES_OUT, dtype={"sound_cue": str})

    summary = {}

    # Demographics: missing values are ignored, except for native language.
    summary["age_counts"] = df["age"].value_counts().sort_index().to_dict()
    summary["gender_counts"] = df["gender"].value_counts().sort_index().to_dict()

    native_counts = {}
    for raw in df["native_tongue"]:
        label = normalize_native_tongue(raw) or "(missing)"
        native_counts[label] = native_counts.get(label, 0) + 1
    summary["native_language_counts"] = dict(
        sorted(native_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    # Listening habits.
    summary["listening_frequency"] = metric_block(df["listening_frequency"], ordinal_max=4)
    summary["listening_years"] = metric_block(df["listening_amount_yrs"])
    summary["listening_hours_per_week"] = metric_block(df["listening_amount_hrw"])
    summary["listening_podcasts_per_month"] = metric_block(df["listening_amount_pcm"])

    # Per topic.
    for topic in ("ne", "cpr", "gmo"):
        rows = df[df["topic"] == topic]
        summary[topic] = {
            "num_participants": int(len(rows)),
            "participant_distr": {cond: int(len(rows[rows["condition"] == cond])) for cond in ["without", "before", "after", "enclosing", "concurrent"]},
            "recall_count": metric_block(rows["recall_count"]),
            "recall_early": metric_block(rows["recall_early"]),
            "recall_middle": metric_block(rows["recall_middle"]),
            "recall_late": metric_block(rows["recall_late"]),
            "perceived_density": metric_block(rows["podcast_density"], ordinal_max=5),
            "perceived_pace": metric_block(rows["podcast_pace"], ordinal_max=5),
            "bm_recognized_b_correct": count_boolean(rows["bm_recognized_b"], True),
            "recognized_b_distr": {cond: count_boolean(rows.loc[rows["condition"] == cond, "bm_recognized_b"], True) for cond in ["without", "before", "after", "enclosing", "concurrent"]},
            "bm_recognized_m_correct": count_boolean(rows["bm_recognized_m"], False),
            "recognized_m_distr": {cond: count_boolean(rows.loc[rows["condition"] == cond, "bm_recognized_m"], False) for cond in ["without", "before", "after", "enclosing", "concurrent"]},
            "bm_rationale_b": rationales_with_context(rows, "bm_rationale_b"),
            "bm_rationale_m": rationales_with_context(rows, "bm_rationale_m"),
        }

    # Per sound cue.
    for cue in ("03", "07", "13"):
        rows = df[df["sound_cue"] == cue]
        summary[cue] = {
            "num_participants": int(len(rows)),
            "conceptual_mapping": clean_text_list(rows["conceptual_mapping"]),
            "acclimate_trend": metric_block(rows["acclimate_trend"], ordinal_max=3),
        }

    # Per condition.
    for condition in ("without", "before", "after", "enclosing", "concurrent"):
        rows = df[df["condition"] == condition]
        if condition == "without":
            summary[condition] = {
                "num_participants": int(len(rows)),
                "pause_clicks": metric_block(rows["pause_button_clicks"]),
                "backtrack_clicks": metric_block(rows["backtrack_button_clicks"]),
                "recall_count": metric_block(rows["recall_count"]),
                "recall_early": metric_block(rows["recall_early"]),
                "recall_middle": metric_block(rows["recall_middle"]),
                "recall_late": metric_block(rows["recall_late"]),
            }
        else:
            summary[condition] = {
                "num_participants": int(len(rows)),
                "pause_clicks": metric_block(rows["pause_button_clicks"]),
                "backtrack_clicks": metric_block(rows["backtrack_button_clicks"]),
                "recall_count": metric_block(rows["recall_count"]),
                "recall_early": metric_block(rows["recall_early"]),
                "recall_middle": metric_block(rows["recall_middle"]),
                "recall_late": metric_block(rows["recall_late"]),
                "acclimate_trend": metric_block(rows["acclimate_trend"], ordinal_max=3),
                "recognizability": metric_block(rows["recognizability"], ordinal_max=5),
                "distraction": metric_block(rows["distraction"], ordinal_max=5),
                "abruptness": metric_block(rows["abruptness"], ordinal_max=5),
                "interruption": metric_block(rows["interruption"], ordinal_max=5),
                "presumed_purpose": responses_with_cue(rows, "presumed_purpose"),
                "elicited_reaction": responses_with_cue(rows, "elicited_reaction"),
                "acclimate_rationale": responses_with_cue(rows, "acclimate_rationale"),
            }

    # Study-wide free-text responses.
    summary["debrief_immediate_reaction"] = clean_text_list(df["debrief_immediate_reaction"])
    summary["debrief_downstream_behavior"] = clean_text_list(df["debrief_downstream_behavior"])
    summary["stats_rationale"] = clean_text_list(df["stats_rationale"])
    summary["task_feedback"] = clean_text_list(df["task_feedback"])

    with open(SUMMARY_OUT, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=jsonable)
    print(f"Wrote {SUMMARY_OUT.name}")

    # Median completion time (completed_at - created_at), missing items ignored.
    created = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    completed = pd.to_datetime(df["completed_at"], utc=True, errors="coerce")
    median_duration = (completed - created).median()
    minutes, seconds = divmod(round(median_duration.total_seconds()), 60)
    print(f"Median completion time: {minutes}m {seconds}s")


# Swap the active call on demand
if __name__ == "__main__":
    # main()                 # build study2_responses_rows.csv from the raw exports
    aggregate_summary()    # build study2_summary.json from the extended CSV
    
    # # Identifying the assigned conditions of the 8 early-exit participants
    # df = pd.read_csv(RESPONSES_OUT, dtype={"sound_cue": str})
    # no_inf = df.loc[df["bm_recognized_b"].isna(), "condition"]
    # print(no_inf.size)
    # print(no_inf)
    # no_inf = df.loc[df["bm_recognized_m"].isna(), "condition"]
    # print(no_inf.size)
    # print(no_inf)
    # no_consent = df.loc[df["informed_consent"].isna(), "condition"]
    # print(no_consent.size)
    # print(no_consent)
    # no_sound = df.loc[df["sound_recognized"] == False, "condition"]
    # print(no_sound.size)
    # print(no_sound)
