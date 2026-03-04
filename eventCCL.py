import numpy as np


class DVSEventCCL:
    """
    Spatiotemporal Clustering (DVS-Specific CCL).
    Operates on the event stream (x, y, t) directly.
    No frames. No cv2.
    """

    def __init__(self, resolution=(128, 128), time_threshold_us=10000):
        self.w, self.h = resolution
        self.dt = time_threshold_us

        # The Surface Map: Stores state of the "Last Event" at every pixel
        # [0] = Timestamp of last event
        # [1] = Cluster ID of last event
        self.surface = np.zeros((self.h, self.w, 2), dtype=np.int64)

        # Initialize with -1 (No cluster)
        self.surface[:, :, 1] = -1

        self.next_label = 0

    def process_events(self, events):
        """
        Input: Structured numpy array of events (x, y, t, p)
        Output: A list of clusters [{'id': 0, 'center': (x,y), 'count': N}, ...]
        """
        # Dictionary to track stats for each active cluster
        # { label_id: {'sum_x': 0, 'sum_y': 0, 'count': 0} }
        active_clusters = {}

        # 1. Iterate through events (Time Ordered)
        for e in events:
            x, y, t = int(e['x']), int(e['y']), int(e['t'])

            # Skip bounds check for speed if we trust data
            if not (0 <= x < self.w and 0 <= y < self.h):
                continue

            # 2. Check Neighbors (3x3 grid) for recent activity
            # We look for the "freshest" label nearby
            found_label = -1

            # Define limits for 3x3 window
            x_min, x_max = max(0, x - 1), min(self.w, x + 2)
            y_min, y_max = max(0, y - 1), min(self.h, y + 2)

            # Extract neighborhood from Surface
            # shape: (h_slice, w_slice, 2)
            region = self.surface[y_min:y_max, x_min:x_max]

            # Find neighbors that are "Recent" (t - last_t < dt)
            # AND have a valid label (!= -1)
            time_diffs = t - region[:, :, 0]
            valid_mask = (time_diffs <= self.dt) & (region[:, :, 1] != -1)

            if np.any(valid_mask):
                # Adopt the label of the nearest/most recent valid neighbor
                # (Simple approach: take the max label found to avoid conflicts)
                labels_in_window = region[valid_mask, 1]
                found_label = labels_in_window[0]

                # Note: A full implementation would handle "Merges" here
                # (Union-Find) if multiple different labels are found.

            # 3. Assign Label
            if found_label != -1:
                my_label = found_label
            else:
                # Create new cluster
                my_label = self.next_label
                self.next_label += 1

            # 4. Update Surface
            self.surface[y, x] = [t, my_label]

            # 5. Accumulate Stats (for Centroid)
            if my_label not in active_clusters:
                active_clusters[my_label] = {'sx': 0, 'sy': 0, 'n': 0}

            active_clusters[my_label]['sx'] += x
            active_clusters[my_label]['sy'] += y
            active_clusters[my_label]['n'] += 1

        # 6. Finalize Centroids
        results = []
        for label, stats in active_clusters.items():
            if stats['n'] > 10:  # Filter noise (min 10 events)
                cx = stats['sx'] // stats['n']
                cy = stats['sy'] // stats['n']
                results.append({
                    'id': label,
                    'center': (cx, cy),
                    'count': stats['n']
                })

        # Sort by size (largest first)
        results.sort(key=lambda k: k['count'], reverse=True)

        # Reset labels periodically to prevent integer overflow
        # (Optional: specialized logic needed for long runs)
        if self.next_label > 100000:
            self.next_label = 0
            self.surface[:, :, 1] = -1

        return results