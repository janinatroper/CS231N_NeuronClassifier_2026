import pandas as pd
import zipfile
import os

def selective_extract():
    print("Loading valid root IDs...")
    df = pd.read_csv("filtered_visual_neuron_types.csv")
    valid_ids = set(df['root_id'].astype(str))
    
    os.makedirs("swc_data", exist_ok=True)
    
    extracted = 0
    skipped = 0
    
    print(f"Starting selective extraction from ZIP. Target: {len(valid_ids)} files.")
    
    with zipfile.ZipFile("FAFB_neuron_skeletons.zip", 'r') as zf:
        for file_info in zf.infolist():
            basename = os.path.basename(file_info.filename)
            if not basename.endswith('.swc'): 
                continue
            
            file_id = basename.replace('.swc', '')
            if file_id in valid_ids:
                zf.extract(file_info, path="swc_data")
                extracted += 1
                if extracted % 5000 == 0:
                    print(f"Extracted {extracted} files...")
            else:
                skipped += 1
                
    print(f"Extraction complete! Successfully extracted {extracted} matched SWCs.")
    print(f"Saved massive disk space by completely bypassing {skipped} irrelevant files.")

if __name__ == "__main__":
    selective_extract()
