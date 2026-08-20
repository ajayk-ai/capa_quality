"""
Classical-only (no LLM, no network) duplicate detection over Event Description
text — Stage 1 of the hybrid pipeline in capa_quality/, run standalone.

For the full hybrid pipeline (adds Gemini-standardized descriptions and a
filterable UI), run: uv run streamlit run ui/app.py
"""
from __future__ import annotations

import pandas as pd

from capa_quality.clustering import classical_cluster, pick_representative

EVENTS_CSV = "data/QualityEvents (1).csv"
OUT_XLSX = "data/duplicate_defect_groups.xlsx"
TEXT_COL = "Event Description"
THRESHOLD = 0.55
OUT_COLS = [
    "Event No", "Event Date", "Product Code", "Functional Department",
    "Event Description", "Defect Group", "Standard Description",
]


def build_offline_report(
    df: pd.DataFrame,
    text_col: str = TEXT_COL,
    threshold: float = THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage-1-only duplicate report. Returns (groups_df, events_out) where
    groups_df is a Pareto of recurring groups (2+ occurrences) and events_out
    is every event tagged with its Defect Group + Standard Description."""
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)
    mask = df[text_col].str.strip() != ""
    descriptions = df.loc[mask, text_col].tolist()

    row_group_id, group_members = classical_cluster(descriptions, threshold=threshold)

    df["Defect Group"] = None
    df["Standard Description"] = None
    idx_list = df.loc[mask].index.tolist()
    representative = {
        gid: pick_representative(descriptions, members)
        for gid, members in group_members.items()
    }
    for pos, row_idx in enumerate(idx_list):
        gid = row_group_id[pos]
        df.at[row_idx, "Defect Group"] = gid
        df.at[row_idx, "Standard Description"] = representative[gid]

    groups_df = pd.DataFrame([
        {
            "Group ID": gid,
            "Occurrences": len(members),
            "Standard Description": representative[gid],
            "Member Descriptions": " | ".join(sorted(set(descriptions[m] for m in members))),
        }
        for gid, members in group_members.items() if len(members) > 1
    ]).sort_values("Occurrences", ascending=False).reset_index(drop=True)

    events_out = df[OUT_COLS].copy()
    return groups_df, events_out


def main() -> None:
    df = pd.read_csv(EVENTS_CSV)
    groups_df, events_out = build_offline_report(df)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xl:
        groups_df.to_excel(xl, sheet_name="Duplicate Groups (Pareto)", index=False)
        events_out.to_excel(xl, sheet_name="All Events Tagged", index=False)

    tagged = events_out["Defect Group"].notna()
    print(f"Total events with a description: {int(tagged.sum())}")
    print(f"Unique groups found: {int(events_out.loc[tagged, 'Defect Group'].nunique())}")
    print(f"Groups with 2+ occurrences (recurring defects): {len(groups_df)}")
    print(f"Events covered by recurring groups: {groups_df['Occurrences'].sum()}")
    print(f"Report written to {OUT_XLSX}")


if __name__ == "__main__":
    main()