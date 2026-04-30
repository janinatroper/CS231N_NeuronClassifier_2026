import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from tqdm import tqdm

# Suppress pandas deprecation warnings safely
warnings.filterwarnings('ignore')

from preprocessing import preprocess_neuron

def process_single_file(path):
    # Instantantly skip if the file is already cached!
    cache_dir = "voxel_cache"
    basename = os.path.basename(path)
    cache_filename = basename.replace('.swc', '_voxels_64.npy')
    cache_path = os.path.join(cache_dir, cache_filename)
    if os.path.exists(cache_path):
        return True
        
    try:
        # Pass the file path into the native caching function
        preprocess_neuron(path, grid_size=64)
        return True
    except Exception as e:
        print(f"  [WARN] Failed on {path}: {e}")
        return False

if __name__ == "__main__":
    swc_files = [os.path.join('swc_data', f) for f in os.listdir('swc_data') if f.endswith('.swc')]
    print(f"Warming up cache for {len(swc_files)} neurons using Multi-Core Processing...")
    
    start_time = time.time()
    
    # We use ProcessPoolExecutor here instead of a simple for-loop 
    # to blast through the 75,000 files simultaneously on all your MacBook CPU cores!
    success = 0
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_single_file, path): path for path in swc_files}
        
        for future in tqdm(as_completed(futures), total=len(swc_files), desc="Caching Voxels"):
            if future.result():
                success += 1
                
    print(f"\n[V] Cache warmup complete! Successfully securely cached {success}/{len(swc_files)} files in {(time.time()-start_time)/60:.1f} minutes.")
    print("You are officially cleared to run `python train.py` immediately!")
