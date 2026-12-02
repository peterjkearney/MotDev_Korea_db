"""2D sequence normalisation and per-rep features for movement grading (OpenPose BODY_25, one camera)."""
import numpy as np

CONF = 0.3
ANGLES = {  # angle at the middle joint
    "Relbow": ("Rsho", "Relb", "Rwri"), "Lelbow": ("Lsho", "Lelb", "Lwri"),
    "Rknee": ("Rhip", "Rknee", "Rank"), "Lknee": ("Lhip", "Lknee", "Lank"),
    "Rhip": ("neck", "Rhip", "Rknee"), "Lhip": ("neck", "Lhip", "Lknee"),
    "Rshoulder": ("Rhip", "Rsho", "Relb"), "Lshoulder": ("Lhip", "Lsho", "Lelb"),
}


class Layout:
    """Which source joints are used and what they are called.  Every layout names at least
    neck, midhip, shoulders, elbows, wrists, hips, knees and ankles, which the features rely on."""

    def __init__(self, joints, names):
        self.joints, self.names = joints, names
        self.J = {n: i for i, n in enumerate(names)}
        swap = lambda n: n.replace("R", "L", 1) if n[0] == "R" else n.replace("L", "R", 1) if n[0] == "L" else n
        self.flip = [self.J[swap(n)] for n in names]        # left/right partners, for the mirror augmentation


# OpenPose BODY_25: nose, neck, arms, mid-hip, legs, big toes and heels (eyes, ears and small toes dropped)
BODY25 = Layout([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 21, 22, 24],
                ["nose", "neck", "Rsho", "Relb", "Rwri", "Lsho", "Lelb", "Lwri", "midhip", "Rhip", "Rknee", "Rank",
                 "Lhip", "Lknee", "Lank", "Ltoe", "Lheel", "Rtoe", "Rheel"])
# H36M-17 (MotionBERT's joints): thorax stands in for neck; head-top dropped (missing from most of our 2D)
H36M = Layout([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16],
              ["midhip", "Rhip", "Rknee", "Rank", "Lhip", "Lknee", "Lank", "spine", "neck", "nose",
               "Lsho", "Lelb", "Lwri", "Rsho", "Relb", "Rwri"])
JOINTS, NAMES, J, FLIP = BODY25.joints, BODY25.names, BODY25.J, BODY25.flip


def _interp(x, valid):
    """Fill invalid frames of one coordinate series by linear interpolation (ends held)."""
    if valid.sum() < 2:
        return np.full_like(x, np.nan)
    t = np.arange(len(x))
    return np.interp(t, t[valid], x[valid])


def normalise(xy, score, lay=BODY25):
    """2D OpenPose track (T,25,2) + confidences -> body-centred sequence; see normalise_seq."""
    x = xy.astype(float).copy()
    x[..., 1] *= -1                                         # image y points down
    return normalise_seq(x, score > CONF, conf=score, min_scale=1.0, lay=lay)


def normalise_seq(x, valid, conf=None, min_scale=1.0, lay=BODY25):
    """Body-centred, body-scaled sequence from BODY_25 joints in 2 or 3 dimensions.

    x (T,25,D) with axis 0 = lateral, axis 1 = up (and axis 2 = depth); valid (T,25) marks trusted joints.
    Returns (pose (T,19,D), root (T,D), quality dict) or None if the body scale cannot be measured.
    pose: joints relative to mid-hip, in units of the rep's median neck-to-mid-hip length.
    root: mid-hip path relative to its median, same units.
    Untrusted joints are interpolated in time; quality reports how much was filled.
    """
    JOINTS, J = lay.joints, lay.J
    x, seen = x[:, JOINTS].astype(float), valid[:, JOINTS]
    D = x.shape[2]
    frames = seen.any(axis=1)
    if frames.sum() < 10:
        return None
    lo, hi = np.flatnonzero(frames)[[0, -1]]                # trim frames before/after the child is detected
    x, seen = x[lo:hi + 1], seen[lo:hi + 1]
    filled = np.stack([np.stack([_interp(x[:, j, k], seen[:, j]) for k in range(D)], -1)
                       for j in range(len(JOINTS))], 1)
    torso = np.linalg.norm(filled[:, J["neck"]] - filled[:, J["midhip"]], axis=1)
    ok = seen[:, J["neck"]] & seen[:, J["midhip"]]
    if ok.sum() < 5:
        return None
    scale = np.median(torso[ok])
    if not scale > min_scale:
        return None
    root = filled[:, J["midhip"]]
    pose = (filled - root[:, None]) / scale
    root = (root - np.median(root, axis=0)) / scale
    quality = dict(missing_frac=1 - seen.mean(), undetected_frac=1 - frames[lo:hi + 1].mean(), span=(int(lo), int(hi)))
    if conf is not None:
        quality["mean_conf"] = float(conf[lo:hi + 1][:, JOINTS].mean())
    return pose, root, quality


def _angle(p, a, b, c, J=J):
    u, v = p[:, J[a]] - p[:, J[b]], p[:, J[c]] - p[:, J[b]]
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _stats(name, x, out, which=("mean", "std", "min", "max")):
    f = dict(mean=np.nanmean, std=np.nanstd, min=lambda v: np.nanpercentile(v, 2), max=lambda v: np.nanpercentile(v, 98))
    for w in which:
        out[f"{name}.{w}"] = f[w](x) if np.isfinite(x).any() else np.nan


def rep_features(pose, root, lay=BODY25):
    """Task-agnostic summary features of one rep (dict name -> value)."""
    D = pose.shape[2]
    NAMES, J = lay.names, lay.J
    out = {"log_frames": np.log(len(pose))}
    for n in NAMES:
        if n == "midhip":
            continue
        for k, ax in enumerate("xyz"[:D]):
            _stats(f"{n}.{ax}", pose[:, J[n], k], out)
        speed = np.linalg.norm(np.diff(pose[:, J[n]], axis=0), axis=1)
        _stats(f"{n}.speed", speed, out, ("mean", "max"))
    for n, (a, b, c) in ANGLES.items():
        ang = _angle(pose, a, b, c, J)
        _stats(f"ang.{n}", ang, out)
        _stats(f"angvel.{n}", np.abs(np.diff(ang)), out, ("mean", "max"))
    trunk = np.degrees(np.arctan2(pose[:, J["neck"], 0], pose[:, J["neck"], 1]))   # sideways lean from vertical
    _stats("trunk_lean", trunk, out)
    if D == 3:
        _stats("trunk_pitch", np.degrees(np.arctan2(pose[:, J["neck"], 2], pose[:, J["neck"], 1])), out)
    for k, ax in enumerate("xyz"[:D]):
        _stats(f"root.{ax}", root[:, k], out, ("std", "min", "max"))
    rs = np.linalg.norm(np.diff(root, axis=0), axis=1)
    _stats("root.speed", rs, out, ("mean", "max"))
    out["root.path"] = np.nansum(rs)
    _stats("ankle_dy", pose[:, J["Lank"], 1] - pose[:, J["Rank"], 1], out)          # one foot held up
    horiz = [0] if D == 2 else [0, 2]
    _stats("ankle_sep", np.linalg.norm(pose[:, J["Lank"]][:, horiz] - pose[:, J["Rank"]][:, horiz], axis=1), out)
    _stats("wrist_sep", np.linalg.norm(pose[:, J["Lwri"]] - pose[:, J["Rwri"]], axis=1), out)
    _stats("wrist_height", np.maximum(pose[:, J["Lwri"], 1], pose[:, J["Rwri"], 1]), out)
    return out


def resample(pose, root, T=96):
    """Fixed-length network input (T, 19*D + D): pose and root path, linearly resampled in time."""
    x = np.concatenate([pose.reshape(len(pose), -1), root], axis=1)
    x = np.nan_to_num(x)
    src = np.linspace(0, len(x) - 1, T)
    i = np.floor(src).astype(int)
    j = np.minimum(i + 1, len(x) - 1)
    w = (src - i)[:, None]
    return ((1 - w) * x[i] + w * x[j]).astype(np.float32)
