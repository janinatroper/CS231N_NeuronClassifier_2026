import pandas as pd
import os
import glob
import time

def filter_swc_files():
    print("Loading valid root IDs...")
    df = pd.read_csv("filtered_visual_neuron_types.csv")
    valid_ids = set(df['root_id'].astype(str))
    
    swc_dir = "swc_data/"
    if not os.path.exists(swc_dir):
        print(f"Error: Directory {swc_dir} not found.")
        return
        
    print(f"Found {len(valid_ids)} valid root IDs in the filtered data.")
    print("Scanning SWC files...")
    all_swc_files = glob.glob(os.path.join(swc_dir, "*.swc"))
    
    removed_count = 0
    kept_count = 0
    
    for file_path in all_swc_files:
        basename = os.path.basename(file_path)
        file_id = basename.replace('.swc', '')
        
        if file_id not in valid_ids:
            os.remove(file_path)
            removed_count += 1
        else:
            kept_count += 1
            
    print(f"Filtering complete.")
    print(f"Kept: {kept_count} SWC files")
    print(f"Removed: {removed_count} SWC files")

if __name__ == "__main__":
    filter_swc_files()
