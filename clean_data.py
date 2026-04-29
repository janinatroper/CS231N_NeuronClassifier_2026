import pandas as pd

# Load main annotation CSV
annotations = pd.read_csv("visual_neuron_types.csv")
annotations.columns = annotations.columns.str.strip()

# Load your special types CSV
special_types = pd.read_csv("medulla_neuron_list.csv")

# Clean whitespace to ensure accurate matching
special_types['type'] = special_types['type'].astype(str).str.strip()
annotations['type'] = annotations['type'].astype(str).str.strip()

# Filter annotations
filtered_annotations = annotations[annotations['type'].isin(special_types['type'])]

# Save filtered CSV
filtered_annotations.to_csv("filtered_visual_neuron_types.csv", index=False)
print(f"Filtered {len(filtered_annotations)} rows.")