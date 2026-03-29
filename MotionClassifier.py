"""
DVS TRAJECTORY CNN -- Clockwise Motion Classifier
==================================================
Binary classifier: clockwise arm motion vs everything else.

Positive (label 0): left_arm_clockwise + right_arm_clockwise
Negative (label 1): subsampled from all other DVS128Gesture classes
                    (randomly sampled to match positive count -- balanced 1:1)

Commands:
  python3 dvs_trajectory.py extract     # Build raw dataset from GIFs
  python3 dvs_trajectory.py filter      # OpenCV editor: manually keep/reject positives
                                        # Negatives auto-subsampled to match kept positives
  python3 dvs_trajectory.py visualize   # Browse final balanced dataset
  python3 dvs_trajectory.py train       # Train CNN
  python3 dvs_trajectory.py all         # extract -> filter -> train
"""

import cv2
import numpy as np
import pickle
import torch
import torch.nn as nn
import sys
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from PIL import Image

from eventCCL import DVSEventCCL

# ==============================================================================
#  CONFIG
# ==============================================================================
GESTURES_DIR   = Path("processed_gestures")
RAW_FILE       = "dvs_clockwise_raw.pkl"       # output of extract (unfiltered)
DATASET_FILE   = "dvs_clockwise_dataset.pkl"   # output of filter + synthetic
MODEL_FILE     = "dvs_clockwise_cnn.pth"
IMG_SIZE       = 64
WINDOW_FRAMES  = 30
SENSOR_W       = 128
SENSOR_H       = 128
EVENT_THRESH   = 30

LABEL_CLOCKWISE = 0
LABEL_NEGATIVE  = 1
NUM_CLASSES     = 2

CLOCKWISE_NAMES = {'left_arm_clockwise', 'right_arm_clockwise'}

ALL_KNOWN_CLASSES = {
    'left_arm_clockwise', 'right_arm_counter_clockwise',
    'left_arm_counter_clockwise', 'arm_roll', 'right_arm_clockwise',
    'left_hand_wave', 'hand_clapping', 'right_hand_wave',
    'air_guitar', 'air_drums', 'other',
}


# ==============================================================================
#  FOVEAL TRACKER
# ==============================================================================
class FovealTracker:
    def __init__(self):
        self.center    = (SENSOR_W // 2, SENSOR_H // 2)
        self.prev      = None
        self.velocity  = np.array([0.0, 0.0])
        self.alpha_pos = 0.5
        self.alpha_vel = 0.3
        self.ccl       = DVSEventCCL()

    def step(self, events):
        clusters = self.ccl.process_events(events)
        if clusters:
            tx, ty = clusters[0]['center']
            if self.prev is not None:
                inst_v = np.array([tx - self.prev[0], ty - self.prev[1]], dtype=float)
                self.velocity = (self.alpha_vel * inst_v +
                                 (1 - self.alpha_vel) * self.velocity)
            self.prev = (tx, ty)
            cx = int(self.center[0] * (1 - self.alpha_pos) + tx * self.alpha_pos)
            cy = int(self.center[1] * (1 - self.alpha_pos) + ty * self.alpha_pos)
            self.center = (cx, cy)
        else:
            self.velocity *= 0.5
        return self.center, self.velocity.copy()


# ==============================================================================
#  GIF -> EVENTS
# ==============================================================================
def gif_frame_to_events(gray_frame, frame_idx, threshold=EVENT_THRESH):
    h, w   = gray_frame.shape
    left   = gray_frame[:, :w // 2]
    ys, xs = np.where(left > threshold)
    if len(xs) == 0:
        return None
    intensities = left[ys, xs].astype(np.uint8)
    events = np.zeros(len(xs), dtype=[
        ('x', np.int16), ('y', np.int16),
        ('t', np.int64), ('p', np.int8),
    ])
    events['x'] = xs
    events['y'] = ys
    events['t'] = np.int64(frame_idx) * 33000
    events['p'] = (intensities > 127).astype(np.int8)
    return events


# ==============================================================================
#  CENTROID HISTORY -> KEYPOINT ARRAY
# ==============================================================================
def centres_to_keypoints(centres, window_frames=WINDOW_FRAMES):
    centres = np.array(centres, dtype=np.float32)
    norm    = (centres - np.array([SENSOR_W / 2, SENSOR_H / 2])) / (SENSOR_W / 2)
    n       = len(norm)
    idx     = np.linspace(0, n - 1, window_frames)
    kp      = np.zeros((window_frames, 26), dtype=np.float32)
    for dim in range(2):
        resampled        = np.interp(idx, np.arange(n), norm[:, dim])
        kp[:, 10 + dim]  = resampled
        kp[:, 12 + dim]  = resampled
    smoothed = np.array([np.interp(idx, np.arange(n), norm[:, d]) for d in range(2)]).T
    kernel   = np.ones(5) / 5
    for dim in range(2):
        kp[:, 6 + dim] = np.convolve(smoothed[:, dim], kernel, mode='same')
        kp[:, 8 + dim] = kp[:, 6 + dim]
    return kp


# ==============================================================================
#  TRAJECTORY RENDERING  (directional colour encoding)
# ==============================================================================
def _hsv_to_bgr(h, s, v):
    """
    h: 0-179 (OpenCV hue), s: 0-255, v: 0-255
    Returns (b, g, r) float tuple in 0-1 range.
    """
    px = np.uint8([[[h, s, v]]])
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0][0]
    return (bgr[0] / 255.0, bgr[1] / 255.0, bgr[2] / 255.0)


def render_trajectory(keypoints_window, img_size=IMG_SIZE):
    """
    Render wrist trajectory as 64x64 RGB image with directional colour encoding.

    Primary wrist trail:
      - Hue   = instantaneous direction of motion (angle of velocity vector)
                Clockwise circle cycles through hues in one direction.
                Counter-clockwise cycles in the opposite direction.
                A straight line stays near a single hue.
      - Value = temporal brightness (recent = bright, old = dim)
      - Width = increases toward end of trajectory (most recent = thickest)

    Secondary wrist: dim green trail (spatial context)
    Elbow:           dim blue trail  (limb geometry context)

    Start dot: dark yellow   End dot: bright white
    """
    l_wrist = keypoints_window[:, 10:12]
    r_wrist = keypoints_window[:, 12:14]
    if np.sum(np.abs(np.diff(l_wrist, axis=0))) > np.sum(np.abs(np.diff(r_wrist, axis=0))):
        primary, secondary, elbow = l_wrist, r_wrist, keypoints_window[:, 6:8]
    else:
        primary, secondary, elbow = r_wrist, l_wrist, keypoints_window[:, 8:10]

    all_pts = np.vstack([primary, secondary, elbow])
    x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
    y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
    max_range = max(x_max - x_min, y_max - y_min, 0.3)
    x_ctr = (x_min + x_max) / 2
    y_ctr = (y_min + y_max) / 2
    margin = 0.1

    def to_px(pt):
        px = int((pt[0] - x_ctr) / max_range * (1 - 2 * margin) * img_size + img_size / 2)
        py = int((pt[1] - y_ctr) / max_range * (1 - 2 * margin) * img_size + img_size / 2)
        return (np.clip(px, 0, img_size - 1), np.clip(py, 0, img_size - 1))

    img = np.zeros((img_size, img_size, 3), dtype=np.float32)
    n = len(primary)

    for i in range(1, n):
        age = i / n  # 0=old  1=recent

        # Direction of motion at this step
        dx = primary[i][0] - primary[i - 1][0]
        dy = primary[i][1] - primary[i - 1][1]

        # atan2 gives angle in radians (-pi to pi)
        # Map to OpenCV hue (0-179)
        angle = np.arctan2(dy, dx)  # -pi .. pi
        hue = int((angle + np.pi) / (2 * np.pi) * 179)  # 0..179

        # Brightness = temporal age (dim old, bright recent)
        value = int((0.2 + 0.8 * age) * 255)

        # Full saturation so direction colour is vivid
        colour = _hsv_to_bgr(hue, 255, value)

        # Line thickness increases toward end
        th = max(1, int(1 + 2 * age))
        cv2.line(img, to_px(primary[i - 1]), to_px(primary[i]), colour, th)

        # Secondary wrist: dim green (spatial context, no direction)
        b_sec = 0.1 + 0.3 * age
        cv2.line(img, to_px(secondary[i - 1]), to_px(secondary[i]),
                 (0, b_sec, 0), max(1, th - 1))

        # Elbow: dim blue (limb geometry context)
        cv2.line(img, to_px(elbow[i - 1]), to_px(elbow[i]),
                 (0, 0, 0.1 + 0.2 * age), 1)

    # Start dot (dark yellow) and end dot (bright white)
    cv2.circle(img, to_px(primary[0]), 3, (0.0, 0.2, 0.2), -1)
    cv2.circle(img, to_px(primary[-1]), 4, (1.0, 1.0, 1.0), -1)
    return img


# ==============================================================================
#  PROCESS ONE GIF
# ==============================================================================
def parse_label(stem):
    parts = stem.split('_', 2)
    if len(parts) < 3:
        return None
    class_name = parts[2]
    if class_name not in ALL_KNOWN_CLASSES:
        return None
    return LABEL_CLOCKWISE if class_name in CLOCKWISE_NAMES else LABEL_NEGATIVE


def process_gif(gif_path, label):
    tracker = FovealTracker()
    centres = []
    try:
        gif       = Image.open(gif_path)
        frame_idx = 0
        while True:
            gray   = np.array(gif.convert('L'))
            events = gif_frame_to_events(gray, frame_idx)
            if events is not None:
                centre, _ = tracker.step(events)
                centres.append(centre)
            elif centres:
                centres.append(centres[-1])
            frame_idx += 1
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    except Exception:
        return None, None
    if len(centres) < 5:
        return None, None
    trail_img = render_trajectory(centres_to_keypoints(centres))
    return trail_img, label


# ==============================================================================
#  EXTRACT  (saves raw unfiltered dataset)
# ==============================================================================
def extract():
    print("=" * 60)
    print("  DVS CLOCKWISE EXTRACT  (no filtering)")
    print("=" * 60)

    if not GESTURES_DIR.exists():
        print(f"  ERROR: {GESTURES_DIR}/ not found"); return

    gif_files = sorted(GESTURES_DIR.glob("*.gif"))
    print(f"  Found {len(gif_files)} GIFs\n")

    X, y  = [], []
    n_pos = 0
    n_neg = 0
    skip  = 0

    for i, gif_path in enumerate(gif_files):
        label = parse_label(gif_path.stem)
        if label is None:
            skip += 1; continue

        trail_img, lbl = process_gif(gif_path, label)
        if trail_img is not None:
            X.append(trail_img); y.append(lbl)
            if lbl == LABEL_CLOCKWISE: n_pos += 1
            else:                      n_neg += 1
        else:
            skip += 1

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(gif_files)}  pos: {n_pos}  neg: {n_neg}  skip: {skip}")

    print(f"\n  Clockwise : {n_pos}")
    print(f"  Negative  : {n_neg}")
    print(f"  Skipped   : {skip}")
    print(f"  Total     : {len(X)}")

    with open(RAW_FILE, 'wb') as f:
        pickle.dump({
            'X': np.array(X, dtype=np.float32),
            'y': np.array(y, dtype=np.int64),
        }, f)
    print(f"\n  Saved raw -> {RAW_FILE}")
    print(f"  Next: run 'filter' to manually review positives")


# ==============================================================================
#  FILTER  (OpenCV human review of positive samples)
# ==============================================================================
def filter():
    """
    Shows each positive trail image full-screen with keyboard controls.
    KEEP  -> Space or K   (bright green border)
    REJECT -> R or Delete  (red border, discarded)
    UNDO  -> Z             (go back one)
    QUIT  -> Q             (save progress and exit)

    Negatives are passed through untouched.
    Kept positives + all negatives -> DATASET_FILE
    """
    if not Path(RAW_FILE).exists():
        print(f"  ERROR: {RAW_FILE} not found. Run extract first."); return

    with open(RAW_FILE, 'rb') as f:
        data = pickle.load(f)
    X, y = data['X'], data['y']

    pos_idx = np.where(y == LABEL_CLOCKWISE)[0]
    neg_idx = np.where(y == LABEL_NEGATIVE)[0]
    print(f"  {len(pos_idx)} positives to review  |  {len(neg_idx)} negatives (auto-kept)")
    print(f"  SPACE/K = keep   R/Del = reject   Z = undo   Q = quit + save\n")

    decisions   = {}   # idx -> True (keep) / False (reject)
    review_list = list(pos_idx)
    i           = 0
    DSP         = 400

    cv2.namedWindow("Filter Positives", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Filter Positives", DSP + 300, DSP + 80)

    while i < len(review_list):
        idx = review_list[i]
        img = (X[idx] * 255).astype(np.uint8)
        img = cv2.resize(img, (DSP, DSP), interpolation=cv2.INTER_NEAREST)

        canvas = np.zeros((DSP + 80, DSP + 300, 3), dtype=np.uint8)
        canvas[40:40+DSP, 20:20+DSP] = img

        # Border colour based on current decision
        if idx in decisions:
            border_col = (0, 255, 0) if decisions[idx] else (0, 0, 255)
            cv2.rectangle(canvas, (19, 39), (20+DSP, 40+DSP), border_col, 3)

        # Info panel
        kept    = sum(1 for v in decisions.values() if v)
        rejected = sum(1 for v in decisions.values() if not v)
        pending = len(review_list) - len(decisions)

        cv2.putText(canvas, f"Sample {i+1}/{len(review_list)}",
                    (DSP+30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.putText(canvas, f"Kept   : {kept}",
                    (DSP+30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,255,100), 1)
        cv2.putText(canvas, f"Reject : {rejected}",
                    (DSP+30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,255), 1)
        cv2.putText(canvas, f"Pending: {pending}",
                    (DSP+30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,100), 1)
        cv2.putText(canvas, "SPACE/K = keep",
                    (DSP+30, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)
        cv2.putText(canvas, "R/Del   = reject",
                    (DSP+30, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)
        cv2.putText(canvas, "Z       = undo",
                    (DSP+30, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)
        cv2.putText(canvas, "Q       = save+quit",
                    (DSP+30, 304), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

        cv2.putText(canvas, "KEEP or REJECT?",
                    (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 60), 2)

        cv2.imshow("Filter Positives", canvas)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord(' '), ord('k'), ord('K')):
            decisions[idx] = True
            i += 1
        elif key in (ord('r'), ord('R'), 255):   # 255 = Delete on some systems
            decisions[idx] = False
            i += 1
        elif key in (ord('z'), ord('Z')) and i > 0:
            i -= 1   # undo — re-show previous
        elif key in (ord('q'), ord('Q')):
            print(f"  Quit early at {i}/{len(review_list)}")
            break

    cv2.destroyAllWindows()

    # Build final dataset:
    #   kept positives (human-reviewed)
    #   + randomly subsampled negatives to exactly match positive count
    kept_idx  = [idx for idx, keep in decisions.items() if keep]
    n_kept    = len(kept_idx)
    rejected  = sum(1 for v in decisions.values() if not v)

    rng          = np.random.default_rng(42)
    neg_idx_shuf = rng.permutation(neg_idx)
    neg_to_use   = neg_idx_shuf[:n_kept]   # subsample to match positives

    final_X, final_y = [], []
    for idx in kept_idx:
        final_X.append(X[idx]); final_y.append(LABEL_CLOCKWISE)
    for idx in neg_to_use:
        final_X.append(X[idx]); final_y.append(LABEL_NEGATIVE)

    print(f"\n  Review complete:")
    print(f"  Kept positives : {n_kept}")
    print(f"  Rejected       : {rejected}")
    print(f"  Negatives used : {len(neg_to_use)} / {len(neg_idx)} available")
    print(f"  Total          : {len(final_X)}  (balanced 1:1)")

    with open(DATASET_FILE, 'wb') as f:
        pickle.dump({
            'X': np.array(final_X, dtype=np.float32),
            'y': np.array(final_y, dtype=np.int64),
        }, f)
    print(f"  Saved -> {DATASET_FILE}")
    print(f"  Next: run 'train'")



# ==============================================================================
#  VISUALIZE
# ==============================================================================
def visualize():
    if not Path(DATASET_FILE).exists():
        print(f"  ERROR: {DATASET_FILE} not found"); return

    with open(DATASET_FILE, 'rb') as f:
        data = pickle.load(f)
    X, y = data['X'], data['y']

    pos_idx = np.where(y == LABEL_CLOCKWISE)[0]
    neg_idx = np.where(y == LABEL_NEGATIVE)[0]
    print(f"  {len(pos_idx)} clockwise  |  {len(neg_idx)} negative  |  SPACE=next  Q=quit")

    DSP      = 280
    M        = 15
    pair     = 0
    pos_shuf = np.random.permutation(pos_idx)
    neg_shuf = np.random.permutation(neg_idx)

    while True:
        canvas = np.zeros((DSP + 80, DSP*2 + M*3, 3), dtype=np.uint8)
        pi = pos_shuf[pair % len(pos_shuf)]
        ni = neg_shuf[pair % len(neg_shuf)]

        canvas[40:40+DSP, M:M+DSP]           = cv2.resize((X[pi]*255).astype(np.uint8), (DSP,DSP), interpolation=cv2.INTER_NEAREST)
        canvas[40:40+DSP, DSP+M*2:DSP*2+M*2] = cv2.resize((X[ni]*255).astype(np.uint8), (DSP,DSP), interpolation=cv2.INTER_NEAREST)

        cv2.putText(canvas, f"CLOCKWISE #{pi}", (M, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,255,100), 2)
        cv2.putText(canvas, f"NEGATIVE #{ni}", (DSP+M*2, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,100,255), 2)
        cv2.rectangle(canvas, (M,40),       (M+DSP,40+DSP),       (100,255,100), 2)
        cv2.rectangle(canvas, (DSP+M*2,40), (DSP*2+M*2,40+DSP),   (100,100,255), 2)

        cv2.imshow("Clockwise vs Negative", canvas)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'): break
        if key == ord(' '): pair += 1
    cv2.destroyAllWindows()


# ==============================================================================
#  CNN
# ==============================================================================
class TrajectoryCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*4*4, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ==============================================================================
#  AUGMENTATION
# ==============================================================================
def augment_img(img):
    aug   = img.copy()
    aug  += np.random.normal(0, 0.02, aug.shape).astype(np.float32)
    aug  *= np.random.uniform(0.85, 1.15)
    angle = np.random.uniform(-15, 15)
    M     = cv2.getRotationMatrix2D((IMG_SIZE/2, IMG_SIZE/2), angle, 1.0)
    aug   = cv2.warpAffine(aug, M, (IMG_SIZE, IMG_SIZE))
    return np.clip(aug, 0, 1)


# ==============================================================================
#  TRAIN
# ==============================================================================
def train():
    print("=" * 60)
    print("  TRAIN DVS CLOCKWISE CNN  (binary)")
    print("=" * 60)

    if not Path(DATASET_FILE).exists():
        print(f"  ERROR: {DATASET_FILE} not found. Run filter + synthetic first."); return

    with open(DATASET_FILE, 'rb') as f:
        data = pickle.load(f)
    X, y = data['X'], data['y']

    n_pos = int((y == LABEL_CLOCKWISE).sum())
    n_neg = int((y == LABEL_NEGATIVE).sum())
    print(f"  Raw: {len(X)} total  |  pos: {n_pos}  neg: {n_neg}")

    # Split BEFORE augmentation -- test set is raw, unaugmented, never seen
    X_temp, X_te_raw, y_temp, y_te_raw = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_raw_tr, X_raw_va, y_raw_tr, y_raw_va = train_test_split(
        X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp)

    print(f"  Split -> Train: {len(X_raw_tr)}  Val: {len(X_raw_va)}  Test: {len(X_te_raw)}")

    # Augment training set -- equal 5x for both classes (dataset already balanced 1:1)
    X_a, y_a = [], []
    for i in range(len(X_raw_tr)):
        X_a.append(X_raw_tr[i]); y_a.append(y_raw_tr[i])
        for _ in range(4):   # 4 augmented + 1 original = 5x
            X_a.append(augment_img(X_raw_tr[i])); y_a.append(y_raw_tr[i])

    X_tr = np.array(X_a,       dtype=np.float32).transpose(0,3,1,2)
    y_tr = np.array(y_a,       dtype=np.int64)
    X_va = np.array(X_raw_va,  dtype=np.float32).transpose(0,3,1,2)
    y_va = np.array(y_raw_va,  dtype=np.int64)
    X_te = np.array(X_te_raw,  dtype=np.float32).transpose(0,3,1,2)
    y_te = np.array(y_te_raw,  dtype=np.int64)

    n_tr_pos = int((y_tr == LABEL_CLOCKWISE).sum())
    n_tr_neg = int((y_tr == LABEL_NEGATIVE).sum())
    print(f"  After aug -> Train: {len(X_tr)} (pos:{n_tr_pos} neg:{n_tr_neg})  "
          f"Val: {len(X_va)}  Test: {len(X_te)}\n")

    # Weighted sampler -- guarantees balanced batches regardless of pool ratio
    sample_weights = np.where(
        y_tr == LABEL_CLOCKWISE,
        len(y_tr) / (2.0 * max(n_tr_pos, 1)),
        len(y_tr) / (2.0 * max(n_tr_neg, 1))
    )
    sampler = WeightedRandomSampler(
        weights=torch.FloatTensor(sample_weights),
        num_samples=len(y_tr),
        replacement=True
    )
    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=32, sampler=sampler)

    Xv = torch.FloatTensor(X_va); yv = torch.LongTensor(y_va)
    Xt = torch.FloatTensor(X_te); yt = torch.LongTensor(y_te)

    # Loss weights as secondary guard
    counts  = np.bincount(y_tr, minlength=NUM_CLASSES).astype(float)
    weights = torch.FloatTensor(len(y_tr) / (NUM_CLASSES * np.maximum(counts, 1)))

    model     = TrajectoryCNN()
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    best_f1   = 0.0
    patience  = 0
    PAT_LIMIT = 60

    for epoch in range(400):
        model.train()
        total_loss = 0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        scheduler.step(avg_loss)

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(Xv), dim=1).numpy()
        yv_np    = yv.numpy()
        pos_mask = yv_np == LABEL_CLOCKWISE
        neg_mask = ~pos_mask

        tp = int(((preds == LABEL_CLOCKWISE) & pos_mask).sum())
        fp = int(((preds == LABEL_CLOCKWISE) & neg_mask).sum())
        fn = int(((preds == LABEL_NEGATIVE)  & pos_mask).sum())

        val_acc = (preds == yv_np).mean()
        prec    = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        val_f1  = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        # Checkpoint on F1, not accuracy
        if val_f1 > best_f1:
            best_f1 = val_f1; patience = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_classes': NUM_CLASSES,
                'img_size': IMG_SIZE,
                'window_frames': WINDOW_FRAMES,
            }, MODEL_FILE)
        else:
            patience += 1

        if (epoch + 1) % 20 == 0:
            print(f"  Ep {epoch+1:3d} | Loss {avg_loss:.4f} | "
                  f"Acc {val_acc:.1%} | Rec {rec:.1%} | "
                  f"F1 {val_f1:.3f} | Best F1 {best_f1:.3f} | Pat {patience}/{PAT_LIMIT}")

        if patience >= PAT_LIMIT:
            print(f"  Early stop at epoch {epoch+1}")
            break

    # Evaluation
    model.load_state_dict(torch.load(MODEL_FILE)['model_state_dict'])
    model.eval()

    def evaluate(X_tensor, y_tensor, split_name):
        with torch.no_grad():
            logits   = model(X_tensor)
            probs    = torch.softmax(logits, dim=1)
            preds    = torch.argmax(logits, dim=1).numpy()
        y_np     = y_tensor.numpy()
        pos_prob = probs[:, LABEL_CLOCKWISE].numpy()
        pos_mask = y_np == LABEL_CLOCKWISE
        neg_mask = ~pos_mask

        tp = int(((preds == LABEL_CLOCKWISE) & pos_mask).sum())
        fp = int(((preds == LABEL_CLOCKWISE) & neg_mask).sum())
        fn = int(((preds == LABEL_NEGATIVE)  & pos_mask).sum())
        tn = int(((preds == LABEL_NEGATIVE)  & neg_mask).sum())

        acc  = (tp + tn) / len(y_np)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        print(f"\n  {'='*55}")
        print(f"  {split_name}  ({len(y_np)} samples)")
        print(f"  {'='*55}")
        print(f"  Accuracy  : {acc:.1%}")
        print(f"  Precision : {prec:.1%}")
        print(f"  Recall    : {rec:.1%}")
        print(f"  F1        : {f1:.3f}")
        print(f"\n  Confusion matrix:")
        print(f"                  Pred CW   Pred NEG")
        print(f"  True CW    :   {tp:6d}   {fn:6d}")
        print(f"  True NEG   :   {fp:6d}   {tn:6d}")
        print(f"\n  Threshold sweep:")
        print(f"  {'Thresh':>8}  {'Prec':>7}  {'Rec':>7}  {'F1':>7}  Detected")
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            det  = pos_prob > t
            _tp  = int((det & pos_mask).sum())
            _fp  = int((det & neg_mask).sum())
            _fn  = int((~det & pos_mask).sum())
            _p   = _tp / (_tp + _fp) if (_tp + _fp) > 0 else 0.0
            _r   = _tp / (_tp + _fn) if (_tp + _fn) > 0 else 0.0
            _f1  = 2*_p*_r/(_p+_r) if (_p+_r) > 0 else 0.0
            print(f"  {t:>8.2f}  {_p:>7.1%}  {_r:>7.1%}  {_f1:>7.3f}  "
                  f"{_tp}/{int(pos_mask.sum())}")
        return acc, f1

    evaluate(Xv, yv, "VALIDATION SET")
    test_acc, test_f1 = evaluate(Xt, yt, "TEST SET (held-out)")

    print(f"\n  Saved -> {MODEL_FILE}")
    print(f"  Final test accuracy: {test_acc:.1%}  F1: {test_f1:.3f}")
    print("=" * 60)


# ==============================================================================
#  DEMO  -- replay held-out test samples as simulated real-time inference
# ==============================================================================
def demo():
    """
    Replays every held-out test sample through the trained model one by one,
    simulating real-time inference. Shows:
      - The trail image (what the CNN sees)
      - Confidence bar (clockwise probability)
      - Ground truth label
      - Prediction + correct/wrong indicator
      - Running accuracy and F1 as samples are processed

    Controls: SPACE = next sample   Q = quit
    """
    THRESHOLD = 0.70  # operating point from threshold sweep

    if not Path(MODEL_FILE).exists():
        print(f"  ERROR: {MODEL_FILE} not found. Run train first.");
        return
    if not Path(DATASET_FILE).exists():
        print(f"  ERROR: {DATASET_FILE} not found.");
        return

    # Load model
    ckpt = torch.load(MODEL_FILE, map_location='cpu')
    model = TrajectoryCNN()
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Reconstruct same held-out test split as train()
    with open(DATASET_FILE, 'rb') as f:
        data = pickle.load(f)
    X, y = data['X'], data['y']

    X_temp, X_te, y_temp, y_te = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)

    print(f"  Test set: {len(X_te)} samples  |  threshold: {THRESHOLD}")
    print(f"  SPACE = next   Q = quit\n")

    # Shuffle for more interesting viewing order
    rng = np.random.default_rng(0)
    order = rng.permutation(len(X_te))

    DSP = 360  # trail image display size
    PANEL = 280  # right panel width
    tp = fp = fn = tn = 0

    cv2.namedWindow("DVS Clockwise Inference", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("DVS Clockwise Inference", DSP + PANEL + 40, DSP + 60)

    for rank, i in enumerate(order):
        img_raw = X_te[i]  # (64,64,3) float
        true_lbl = int(y_te[i])

        # Run inference
        inp = torch.FloatTensor(img_raw).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            prob = torch.softmax(model(inp), dim=1)[0, LABEL_CLOCKWISE].item()

        pred_lbl = LABEL_CLOCKWISE if prob > THRESHOLD else LABEL_NEGATIVE
        correct = pred_lbl == true_lbl

        # Update running confusion
        if true_lbl == LABEL_CLOCKWISE and pred_lbl == LABEL_CLOCKWISE:
            tp += 1
        elif true_lbl == LABEL_NEGATIVE and pred_lbl == LABEL_CLOCKWISE:
            fp += 1
        elif true_lbl == LABEL_CLOCKWISE and pred_lbl == LABEL_NEGATIVE:
            fn += 1
        else:
            tn += 1

        run_acc = (tp + tn) / (rank + 1)
        run_pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        run_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        run_f1 = 2 * run_pre * run_rec / (run_pre + run_rec) if (run_pre + run_rec) > 0 else 0.0

        # Build canvas
        canvas = np.zeros((DSP + 60, DSP + PANEL + 40, 3), dtype=np.uint8)
        trail = cv2.resize((img_raw * 255).astype(np.uint8),
                           (DSP, DSP), interpolation=cv2.INTER_NEAREST)
        canvas[30:30 + DSP, 10:10 + DSP] = trail

        # Border: green=correct, red=wrong
        border = (0, 200, 0) if correct else (0, 0, 220)
        cv2.rectangle(canvas, (9, 29), (10 + DSP, 30 + DSP), border, 3)

        # Header
        gt_txt = "CLOCKWISE" if true_lbl == LABEL_CLOCKWISE else "NEGATIVE"
        gt_col = (100, 255, 100) if true_lbl == LABEL_CLOCKWISE else (100, 100, 255)
        cv2.putText(canvas, f"GT: {gt_txt}  [{rank + 1}/{len(order)}]",
                    (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, gt_col, 2)

        # Right panel
        rx = DSP + 25

        # Confidence bar
        bar_h = int(prob * DSP)
        bar_col = (0, int(prob * 255), int((1 - prob) * 255))
        cv2.rectangle(canvas, (rx, 30), (rx + 40, 30 + DSP), (40, 40, 40), -1)
        cv2.rectangle(canvas, (rx, 30 + DSP - bar_h), (rx + 40, 30 + DSP), bar_col, -1)
        thresh_y = 30 + DSP - int(THRESHOLD * DSP)
        cv2.line(canvas, (rx - 5, thresh_y), (rx + 45, thresh_y), (220, 220, 220), 1)
        cv2.putText(canvas, f"{prob:.2f}", (rx, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(canvas, "conf", (rx + 2, 30 + DSP + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        # Prediction
        pred_txt = "CLOCKWISE" if pred_lbl == LABEL_CLOCKWISE else "NEGATIVE"
        pred_col = (100, 255, 100) if pred_lbl == LABEL_CLOCKWISE else (100, 100, 255)
        tick = "OK" if correct else "XX"
        tick_col = (0, 220, 0) if correct else (0, 0, 220)
        cv2.putText(canvas, f"PRED: {pred_txt}", (rx + 55, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, pred_col, 1)
        cv2.putText(canvas, tick, (rx + 55, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, tick_col, 3)

        # Running stats
        cv2.putText(canvas, f"Acc : {run_acc:.1%}", (rx + 55, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, f"Prec: {run_pre:.1%}", (rx + 55, 205),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, f"Rec : {run_rec:.1%}", (rx + 55, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, f"F1  : {run_f1:.3f}", (rx + 55, 255),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (100, 255, 100) if run_f1 > 0.7 else (100, 100, 255), 1)

        # Confusion counts
        cv2.putText(canvas, f"TP:{tp} FP:{fp}", (rx + 55, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 200, 150), 1)
        cv2.putText(canvas, f"FN:{fn} TN:{tn}", (rx + 55, 332),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 200), 1)

        cv2.imshow("DVS Clockwise Inference", canvas)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()
    print(f"\n  Final results on {rank + 1} samples:")
    print(f"  Accuracy  : {run_acc:.1%}")
    print(f"  Precision : {run_pre:.1%}")
    print(f"  Recall    : {run_rec:.1%}")
    print(f"  F1        : {run_f1:.3f}")
    print(f"  TP:{tp}  FP:{fp}  FN:{fn}  TN:{tn}")


# ==============================================================================
#  GIF DEMO  -- replay actual GIF frame by frame with live CNN inference
# ==============================================================================
def gif_demo():
    """
    Replays GIF files from processed_gestures/ frame by frame.
    The left panel shows the raw DVS frame.
    The right panel shows the trail image building up in real time.
    The CNN fires every frame once the buffer has enough history.

    Controls:
      SPACE / N = next GIF (random)
      P         = previous GIF
      Q         = quit
      R         = replay current GIF
    """
    THRESHOLD = 0.70
    FRAME_MS = 80  # ms per GIF frame (~12fps playback)
    DSP = 300  # display size for each panel

    if not Path(MODEL_FILE).exists():
        print(f"  ERROR: {MODEL_FILE} not found. Run train first.");
        return

    # Load model
    ckpt = torch.load(MODEL_FILE, map_location='cpu', weights_only=True)
    model = TrajectoryCNN()
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Collect all GIFs with known labels
    gif_files = sorted(GESTURES_DIR.glob("*.gif"))
    labelled = [(p, parse_label(p.stem)) for p in gif_files]
    labelled = [(p, l) for p, l in labelled if l is not None]

    if not labelled:
        print(f"  ERROR: no GIFs found in {GESTURES_DIR}/");
        return

    print(f"  {len(labelled)} GIFs available")
    print(f"  SPACE/N=next  P=prev  R=replay  Q=quit\n")

    rng = np.random.default_rng(0)
    order = list(rng.permutation(len(labelled)))
    gif_ptr = 0  # index into order

    cv2.namedWindow("DVS GIF Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("DVS GIF Demo", DSP * 2 + 60, DSP + 100)

    def run_gif(gif_path, true_label):
        """Play one GIF, return final prediction and confidence."""
        tracker = FovealTracker()
        centres = []
        conf = 0.0
        pred_lbl = LABEL_NEGATIVE

        try:
            gif = Image.open(gif_path)
            frame_idx = 0

            while True:
                # ── Raw DVS frame ──────────────────────────────────────────────
                raw_gray = np.array(gif.convert('L'))
                h, w = raw_gray.shape
                left_raw = raw_gray[:, :w // 2]  # raw event panel

                # Display raw frame (upscaled, colourised)
                raw_disp = cv2.resize(left_raw, (DSP, DSP),
                                      interpolation=cv2.INTER_NEAREST)
                raw_disp = cv2.applyColorMap(raw_disp, cv2.COLORMAP_BONE)

                # ── Tracker step ───────────────────────────────────────────────
                events = gif_frame_to_events(raw_gray, frame_idx)
                if events is not None:
                    centre, _ = tracker.step(events)
                    centres.append(centre)
                elif centres:
                    centres.append(centres[-1])

                # ── Build trail image ──────────────────────────────────────────
                if len(centres) >= 5:
                    kp = centres_to_keypoints(centres)
                    trail_img = render_trajectory(kp)
                    trail_disp = cv2.resize(
                        (trail_img * 255).astype(np.uint8),
                        (DSP, DSP), interpolation=cv2.INTER_NEAREST)

                    # ── CNN inference ──────────────────────────────────────────
                    inp = torch.FloatTensor(trail_img).permute(2, 0, 1).unsqueeze(0)
                    with torch.no_grad():
                        conf = torch.softmax(model(inp), dim=1)[0, LABEL_CLOCKWISE].item()
                    pred_lbl = LABEL_CLOCKWISE if conf > THRESHOLD else LABEL_NEGATIVE
                else:
                    trail_disp = np.zeros((DSP, DSP, 3), dtype=np.uint8)

                # ── Build canvas ───────────────────────────────────────────────
                canvas = np.zeros((DSP + 100, DSP * 2 + 60, 3), dtype=np.uint8)

                canvas[50:50 + DSP, 10:10 + DSP] = raw_disp
                canvas[50:50 + DSP, DSP + 50:DSP * 2 + 50] = trail_disp

                # Panel labels
                cv2.putText(canvas, "RAW DVS", (10, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
                cv2.putText(canvas, "TRAIL IMAGE", (DSP + 50, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

                # Ground truth label top-right
                gt_txt = "CLOCKWISE" if true_label == LABEL_CLOCKWISE else "NEGATIVE"
                gt_col = (100, 255, 100) if true_label == LABEL_CLOCKWISE else (100, 100, 255)
                cv2.putText(canvas, f"GT: {gt_txt}", (DSP + 50, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, gt_col, 2)

                # Confidence bar at bottom
                bar_w = int(conf * (DSP * 2 + 40))
                bar_col = (0, int(conf * 255), int((1 - conf) * 200))
                cv2.rectangle(canvas,
                              (10, DSP + 60), (DSP * 2 + 50, DSP + 80),
                              (40, 40, 40), -1)
                cv2.rectangle(canvas,
                              (10, DSP + 60), (10 + bar_w, DSP + 80),
                              bar_col, -1)
                thresh_x = 10 + int(THRESHOLD * (DSP * 2 + 40))
                cv2.line(canvas, (thresh_x, DSP + 55), (thresh_x, DSP + 85),
                         (220, 220, 220), 2)

                # Prediction label
                pred_txt = ">>> CLOCKWISE <<<" if pred_lbl == LABEL_CLOCKWISE else "NEGATIVE"
                pred_col = (0, 255, 0) if pred_lbl == LABEL_CLOCKWISE else (120, 120, 120)
                cv2.putText(canvas, f"{pred_txt}  {conf:.2f}",
                            (10, DSP + 98),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, pred_col, 2)

                # Flash green border if clockwise detected
                if pred_lbl == LABEL_CLOCKWISE:
                    cv2.rectangle(canvas, (2, 2),
                                  (DSP * 2 + 57, DSP + 99), (0, 220, 0), 3)

                # GIF name bottom-right
                cv2.putText(canvas, gif_path.stem[:40],
                            (10, DSP + 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

                cv2.imshow("DVS GIF Demo", canvas)

                key = cv2.waitKey(FRAME_MS) & 0xFF
                if key == ord('q'):                  return 'quit', conf, pred_lbl
                if key in (ord(' '), ord('n'), ord('N')): return 'next', conf, pred_lbl
                if key in (ord('p'), ord('P')):      return 'prev', conf, pred_lbl
                if key in (ord('r'), ord('R')):      return 'replay', conf, pred_lbl

                frame_idx += 1
                gif.seek(gif.tell() + 1)

        except EOFError:
            pass
        except Exception as e:
            print(f"  Error: {e}")

        # GIF finished naturally — pause on last frame waiting for keypress
        while True:
            cv2.imshow("DVS GIF Demo", canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):                      return 'quit', conf, pred_lbl
            if key in (ord(' '), ord('n'), ord('N')): return 'next', conf, pred_lbl
            if key in (ord('p'), ord('P')):          return 'prev', conf, pred_lbl
            if key in (ord('r'), ord('R')):          return 'replay', conf, pred_lbl

    # ── Main loop ──────────────────────────────────────────────────────────────
    while True:
        idx = order[gif_ptr % len(order)]
        gif_path, true_label = labelled[idx]

        action, conf, pred = run_gif(gif_path, true_label)

        correct = pred == true_label
        result = "OK" if correct else "MISS"
        print(f"  [{result}] {gif_path.stem:<45} conf={conf:.2f}  "
              f"pred={'CW' if pred == LABEL_CLOCKWISE else 'NEG'}  "
              f"gt={'CW' if true_label == LABEL_CLOCKWISE else 'NEG'}")

        if action == 'quit':
            break
        elif action == 'next':
            gif_ptr += 1
        elif action == 'prev':
            gif_ptr = max(0, gif_ptr - 1)
        elif action == 'replay':
            pass  # gif_ptr unchanged — replays same GIF

    cv2.destroyAllWindows()

# ==============================================================================
#  ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    cmds = {
        'extract': extract,
        'filter': filter,
        'visualize': visualize,
        'train': train,
        'demo': demo,
        'gif_demo': gif_demo(),
    }
    valid = list(cmds.keys()) + ['all']

    if len(sys.argv) < 2 or sys.argv[1] not in valid:
        print("Usage: python3 dvs_trajectory.py "
              "[extract|filter|visualize|train|demo|gif_demo| all]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == 'all':
        extract()
        filter()
        train()
    else:
        cmds[cmd]()