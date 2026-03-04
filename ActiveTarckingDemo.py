import cv2
import imageio
import numpy as np
from tonic.datasets import DVSGesture
from Brain3 import FovealVision_MVP5_Vector

# ==========================================
# 1. SETUP
# ==========================================
print("Loading DVS Gesture dataset...")
try:
    dataset = DVSGesture(save_to='./data', train=True)
    events, label = dataset[9]  # Load raw events (x, y, t, p)
except Exception as e:
    print(f"Dataset error: {e}")
    exit()

# Initialize the new Brain
fv = FovealVision_MVP5_Vector()
zone_config = {0: 128, 1: 48, 2: 24}

# ==========================================
# 2. TIME-BASED PROCESSING LOOP
# ==========================================
output_frames = []
time_window = 3000  # 33ms = ~30 FPS (Standard Video Speed)

# Get time range
start_time = events['t'][0]
end_time = events['t'][-1]
current_time = start_time

print(f"Processing by TIME ({time_window / 1000}ms per frame)...")

while current_time < end_time:
    # --- STEP A: SLICE EVENTS (The Missing Link) ---
    # We grab the raw events for this specific 33ms window
    # np.searchsorted is instant (binary search)
    idx_start = np.searchsorted(events['t'], current_time)
    idx_end = np.searchsorted(events['t'], current_time + time_window)

    event_slice = events[idx_start:idx_end]

    # Skip empty frames
    if len(event_slice) == 0:
        current_time += time_window
        continue

    # --- STEP B: CREATE FRAME (For Visualization) ---
    # We manually build the image from the slice
    frame = np.zeros((128, 128), dtype=np.uint8)
    # Simple histogram accumulation
    np.add.at(frame, (event_slice['y'], event_slice['x']), 1)
    # Normalize visuals
    frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # --- STEP C: PROCESS (Pass BOTH Frame and Events) ---
    # NOW it works: We pass 'frame' for drawing and 'event_slice' for tracking
    result, zone_map, focus_point, velocity = fv.process_frame(
        frame,
        events=event_slice,  # <--- CRITICAL FIX
        zone_resolutions=zone_config
    )

    # --- STEP D: VISUALIZE ---
    comparison = fv.create_comparison(frame, result, zone_map, focus_point, velocity)

    # Overlays
    cv2.putText(comparison, f'Events: {len(event_slice)}', (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    output_frames.append(comparison)

    # Advance time
    current_time += time_window

    # Limit to 100 frames for testing
    if len(output_frames) >= 1000:
        break

# ==========================================
# 3. SAVE GIF
# ==========================================
output_filename = 'vector_tracking_geasture9.gif'
imageio.mimsave(output_filename, output_frames, duration=1000 / 30)  # 30 FPS
print(f"✓ Saved Fixed GIF: {output_filename}")