import numpy as np
import cv2

from eventCCL import DVSEventCCL


class FovealVision_MVP5_Vector:
    """
    Hybrid Approach:
    1. Tracking: Uses 'minMaxLoc' (Brightest Pixel) -> Very stable for simple objects.
    2. Vector: Calculates (Current - Previous) to show direction.
    """

    def __init__(self, resolution=(128, 128)):
        self.resolution = resolution
        self.center = (resolution[0] // 2, resolution[1] // 2)

        # Vector State
        self.prev_target = None
        self.velocity = np.array([0.0, 0.0])

        # Smoothing
        # alpha_pos: How fast the camera follows the hand
        self.alpha_pos = 0.5
        # alpha_vel: How smooth the red arrow looks
        self.alpha_vel = 0.3

        self.dvs_ccl = DVSEventCCL()

    def find_target(self, events):
        clusters = self.dvs_ccl.process_events(events)

        if not clusters:
            return None

        # Return the center of the largest cluster
        return clusters[0]['center']


    def process_frame(self, frame, events=None, zone_resolutions=None):
        if zone_resolutions is None:
            zone_resolutions = {0: 128, 1: 64, 2: 32}

        h, w = frame.shape

        # --- STEP 1: Find Target (Simple Tracker) ---
        target_point = self.find_target(events)

        if target_point is not None:
            curr_x, curr_y = target_point

            # --- STEP 2: Calculate Vector ---
            if self.prev_target is not None:
                prev_x, prev_y = self.prev_target

                # Instant vector
                inst_vx = curr_x - prev_x
                inst_vy = curr_y - prev_y

                # Smooth the arrow (EMA)
                self.velocity = (self.alpha_vel * np.array([inst_vx, inst_vy])) + \
                                ((1 - self.alpha_vel) * self.velocity)

            # Update history
            self.prev_target = (curr_x, curr_y)

            # --- STEP 3: Move Camera (Smoothly) ---
            target_cx = int(self.center[0] * (1 - self.alpha_pos) + curr_x * self.alpha_pos)
            target_cy = int(self.center[1] * (1 - self.alpha_pos) + curr_y * self.alpha_pos)
            self.center = (target_cx, target_cy)

        else:
            # If no target, decay velocity
            self.velocity = self.velocity * 0.5

        # --- STEP 4: Render Zones (Standard) ---
        cx, cy = self.center
        y, x = np.ogrid[:h, :w]
        distances = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        max_dist = np.sqrt(w ** 2 + h ** 2) / 1.5
        norm_distances = distances / max_dist

        zone_map = np.zeros((h, w), dtype=np.uint8)
        num_zones = len(zone_resolutions)
        zone_boundaries = [0.15, 0.40, 1.0]

        for i in range(num_zones):
            lower = 0 if i == 0 else zone_boundaries[i - 1]
            upper = zone_boundaries[i]
            mask = (norm_distances >= lower) & (norm_distances < upper)
            zone_map[mask] = i

        output = np.zeros((h, w), dtype=np.uint8)
        for zone_id, target_res in zone_resolutions.items():
            zone_mask = (zone_map == zone_id)
            if target_res >= h:
                output[zone_mask] = frame[zone_mask]
            else:
                downscaled = cv2.resize(frame, (target_res, target_res), interpolation=cv2.INTER_AREA)
                upscaled = cv2.resize(downscaled, (w, h), interpolation=cv2.INTER_NEAREST)
                output[zone_mask] = upscaled[zone_mask]

        return output, zone_map, self.center, self.velocity

    def create_comparison(self, original, processed, zone_map, focus_point, velocity):
        """ Same visualizer as before """
        processed_rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)

        overlay = np.zeros_like(processed_rgb)
        colors = [(0, 255, 0), (255, 255, 0), (255, 50, 50)]
        for zone_id in range(len(colors)):
            if zone_id < len(colors):
                overlay[zone_map == zone_id] = colors[zone_id]

        final_view = cv2.addWeighted(processed_rgb, 0.7, overlay, 0.3, 0)

        cx, cy = focus_point
        cv2.rectangle(final_view, (cx - 10, cy - 10), (cx + 10, cy + 10), (255, 255, 255), 1)

        # Scale arrow for visibility
        vx, vy = velocity
        if abs(vx) > 0.5 or abs(vy) > 0.5:
            end_point = (int(cx + vx * 3.0), int(cy + vy * 3.0))
            cv2.arrowedLine(final_view, (cx, cy), end_point, (0, 0, 255), 2, tipLength=0.3)
            cv2.putText(final_view, f"V: {vx:.1f},{vy:.1f}", (10, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        return np.hstack([original_rgb, final_view])