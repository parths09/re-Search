from pathlib import Path
from typing import Optional
import os

import pandas as pd
from tqdm import tqdm


def get_docs_dict(
    directory: str = "preprocessed_docs",
    df: Optional[pd.DataFrame] = None,
    max_docs: Optional[int] = None,
):
    if df is None:
        csv_path = Path(__file__).resolve().parents[2] / "arXiv-DataFrame.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"arXiv-DataFrame.csv not found at {csv_path}")

        data = pd.read_csv(csv_path, index_col=0)
        df = data[data["Primary Category"].apply(lambda x: str(x)[:2]) == "cs"]

    # Build fast O(1) lookup by paper id instead of O(N) df.loc inside loop
    df_lookup = df.drop_duplicates(subset=["id"]).set_index("id")

    all_files = sorted(f for f in os.listdir(directory) if f.endswith(".txt"))
    if max_docs is not None:
        all_files = all_files[:max_docs]

    doc_list = []
    for filename in tqdm(all_files, desc="Loading documents", unit="files", total=len(all_files)):
        paper_id = filename.replace("_", "/")[:-4]
        if paper_id not in df_lookup.index:
            continue
        with open(os.path.join(directory, filename), "r", encoding="utf-8", errors="ignore") as f:
            doc_body = f.read()
        row = df_lookup.loc[paper_id]
        doc_list.append(
            {
                "id": paper_id,
                "title": str(row["Title"]),
                "author": str(row["Author"]),
                "abstract": str(row["Summary"]),
                "body": doc_body,
                "link": str(row["Link"]),
                "category": str(row.get("Primary Category", "cs")),
            }
        )
    return doc_list
