import os
import cv2
import imageio
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tonic.datasets import DVSGesture
from Brain3 import FovealVision_MVP5_Vector

# ==========================================
# 1. CONFIGURATION & LABEL MAP
# ==========================================
# The DVSGesture labels correspond to these actions
LABEL_NAMES = [
    "hand_clapping", "right_hand_wave", "left_hand_wave", 
    "right_arm_clockwise", "right_arm_counter_clockwise", 
    "left_arm_clockwise", "left_arm_counter_clockwise", 
    "arm_roll", "air_drums", "air_guitar", "other"
]

OUTPUT_DIR = "processed_gestures"
TIME_WINDOW = 30000  # 30ms slices
ZONE_CONFIG = {0: 128, 1: 48, 2: 24}

# ==========================================
# 2. THE CORE WORKER FUNCTION
# ==========================================
def process_sample(sample_idx):
    """Function that runs on a single CPU core for a single sample."""
    try:
        # Re-loading the dataset object inside the worker is safer for multiprocessing
        dataset = DVSGesture(save_to='./data', train=True)
        events, label_id = dataset[sample_idx]
        label_name = LABEL_NAMES[label_id] if label_id < len(LABEL_NAMES) else "unknown"

        # Initialize Brain for this specific sample
        fv = FovealVision_MVP5_Vector()
        output_frames = []

        # --- VECTORIZED SLICING ---
        start_t, end_t = events['t'][0], events['t'][-1]
        window_starts = np.arange(start_t, end_t, TIME_WINDOW)
        # Vectorized binary search for all indices at once
        indices = np.searchsorted(events['t'], window_starts)

        for i in range(len(indices) - 1):
            idx_start, idx_end = indices[i], indices[i+1]
            event_slice = events[idx_start:idx_end]

            if len(event_slice) == 0:
                continue

            # Build visual frame
            frame = np.zeros((128, 128), dtype=np.uint8)
            np.add.at(frame, (event_slice['y'], event_slice['x']), 1)
            frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            # Process through Brain
            result, zone_map, focus_point, velocity = fv.process_frame(
                frame, events=event_slice, zone_resolutions=ZONE_CONFIG
            )

            # Draw Comparison
            comparison = fv.create_comparison(frame, result, zone_map, focus_point, velocity)
            
            # Add text overlay
            cv2.putText(comparison, f"S:{sample_idx} | {label_name}", (5, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            
            output_frames.append(comparison)

        # Save result
        filename = f"gesture_{sample_idx:03d}_{label_name}.gif"
        save_path = os.path.join(OUTPUT_DIR, filename)
        imageio.mimsave(save_path, output_frames, fps=30)
        
        return f"✓ Sample {sample_idx} saved as {filename}"
    
    except Exception as e:
        return f"✗ Error on Sample {sample_idx}: {str(e)}"

# ==========================================
# 3. MAIN EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Initialize once to ensure data is downloaded
    full_dataset = DVSGesture(save_to='./data', train=True)
    total_samples = len(full_dataset)
    
    print(f"Starting Parallel Processing for {total_samples} samples...")
    print(f"Using {os.cpu_count()} CPU cores.")

    # Process samples in parallel
    with ProcessPoolExecutor() as executor:
        # Change range(total_samples) to a smaller number if you want a quick test
        results = list(executor.map(process_sample, range(total_samples)))

    # Print summary of results
    for r in results:
        print(r)