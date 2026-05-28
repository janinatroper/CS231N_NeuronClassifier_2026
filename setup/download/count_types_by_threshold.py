"""
Query neuPrint and report how many types and neurons are available
at different minimum-count thresholds (300, 250, 200).

Run on Sherlock:
    python download/count_types_by_threshold.py
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neuprint import Client, fetch_custom  # noqa: E402

DATASET = "optic-lobe:v1.1"
SERVER  = "neuprint.janelia.org"
MEDULLA_TYPES_CSV = REPO_ROOT / "medulla_neuron_list.csv"
THRESHOLDS = [300, 250, 200, 0]


def _read_token() -> str:
    p = REPO_ROOT / "token.txt"
    return p.read_text().strip() if p.exists() else ""


def _make_client() -> Client:
    Client.DATASETS_CACHE[f"https://{SERVER}"] = {DATASET: {}}
    return Client(SERVER, dataset=DATASET, token=_read_token())


def main():
    client = _make_client()

    medulla_types = pd.read_csv(MEDULLA_TYPES_CSV, header=None)[0].tolist()
    print(f"{len(medulla_types)} types in medulla_neuron_list.csv\n")

    types_literal = "[" + ", ".join(f'"{t}"' for t in medulla_types) + "]"
    all_counts = fetch_custom(f"""
        MATCH (n:Neuron)
        WHERE exists(n.type) AND n.type IN {types_literal}
        WITH n.type AS type, count(n) AS num_neurons
        RETURN type, num_neurons
        ORDER BY num_neurons DESC
    """, client=client)

    print(f"{'Threshold':>12}  {'Types':>6}  {'Total neurons':>14}  {'New types vs prev':>18}")
    print("-" * 58)

    prev_types = set()
    for threshold in THRESHOLDS:
        subset = all_counts[all_counts["num_neurons"] >= threshold]
        current_types = set(subset["type"].tolist())
        new_types = current_types - prev_types
        print(f">= {threshold:>9}  {len(current_types):>6}  {subset['num_neurons'].sum():>14}  "
              f"{len(new_types):>18} new")
        prev_types = current_types

    print("\nFull breakdown (all types >= 0):")
    print(f"{'Type':<20} {'Count':>8}")
    print("-" * 30)
    for _, row in all_counts.iterrows():
        if row["num_neurons"] >= 300:
            marker = ""
        elif row["num_neurons"] >= 200:
            marker = " *200-299*"
        else:
            marker = " *<200*"
        print(f"  {row['type']:<18} {row['num_neurons']:>8}{marker}")


if __name__ == "__main__":
    main()
