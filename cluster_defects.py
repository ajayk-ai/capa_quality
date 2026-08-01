"""
Classical-only (no LLM, no network) duplicate detection over Event Description
text — Stage 1 of the hybrid pipeline in defect_pipeline.py, run standalone.

For the full hybrid pipeline (adds Gemini-standardized descriptions and a
filterable UI), run: streamlit run app.py
"""
import pandas as pd

from defect_pipeline import classical_cluster, pick_representative


def main():
    df = pd.read_csv("data/QualityEvents (1).csv")
    df["Event Description"] = df["Event Description"].fillna("").astype(str)
    mask = df["Event Description"].str.strip() != ""
    descriptions = df.loc[mask, "Event Description"].tolist()

    row_group_id, group_members = classical_cluster(descriptions, threshold=0.55)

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

    out_cols = [
        "Event No", "Event Date", "Product Code", "Functional Department",
        "Event Description", "Defect Group", "Standard Description",
    ]
    events_out = df[out_cols].copy()

    with pd.ExcelWriter("data/duplicate_defect_groups.xlsx", engine="openpyxl") as xl:
        groups_df.to_excel(xl, sheet_name="Duplicate Groups (Pareto)", index=False)
        events_out.to_excel(xl, sheet_name="All Events Tagged", index=False)

    print(f"Total events with a description: {len(descriptions)}")
    print(f"Unique groups found: {len(group_members)}")
    print(f"Groups with 2+ occurrences (recurring defects): {len(groups_df)}")
    print(f"Events covered by recurring groups: {groups_df['Occurrences'].sum()}")


if __name__ == "__main__":
    main()
