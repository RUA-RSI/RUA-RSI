"""Small image helpers (numpy only). Images are HxWx3 uint8 RGB arrays from robot.observe()."""
import numpy as np


def green_mask(img, margin=30, min_g=80):
    """Pixels that are clearly green (the gripper's fin-ray fingertips). Returns a bool HxW mask."""
    a = img.astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (g > r + margin) & (g > b + margin) & (g > min_g)


def changed_mask(img, ref, thr=40):
    """Pixels whose colour changed by more than `thr` (sum of |dRGB|) between two images of the same camera."""
    return np.abs(img.astype(np.int32) - ref.astype(np.int32)).sum(axis=2) > thr


def centroid(mask, roi=None, min_px=30):
    """(u, v, n) centroid of True pixels, optionally inside roi = (u0, v0, u1, v1). None if fewer than min_px pixels."""
    m = mask
    u0 = v0 = 0
    if roi is not None:
        u0, v0, u1, v1 = [int(round(x)) for x in roi]
        u0, v0 = max(u0, 0), max(v0, 0)
        m = mask[v0:max(v1, v0 + 1), u0:max(u1, u0 + 1)]
    vs, us = np.nonzero(m)
    if len(us) < min_px:
        return None
    return float(us.mean() + u0), float(vs.mean() + v0), int(len(us))


def patch_mean(img, u, v, r=5):
    """Mean RGB (floats) of the (2r+1)^2 patch around pixel (u, v); None if outside the image."""
    h, w = img.shape[:2]
    u, v = int(round(u)), int(round(v))
    if u - r < 0 or v - r < 0 or u + r >= w or v + r >= h:
        return None
    p = img[v - r:v + r + 1, u - r:u + r + 1].reshape(-1, 3).astype(np.float64)
    return [float(x) for x in np.median(p, axis=0)]


def colour_distance(c1, c2):
    """Distance between two RGB colours that is mostly insensitive to brightness: chromaticity difference x 255 plus a
    small brightness term. Same-coloured blocks under similar light give < ~25, different colours usually > 50."""
    a = np.asarray(c1, float) + 1.0
    b = np.asarray(c2, float) + 1.0
    ca, cb = a / a.sum(), b / b.sum()
    return float(np.abs(ca - cb).sum() * 255 * 1.5 + abs(a.sum() - b.sum()) / 3 * 0.25)


def object_mask(img, roi, bg_rgb=None, thr=45):
    """Pixels inside roi = (u0, v0, u1, v1) that differ from the background colour (default: the median of the roi's
    border, i.e. the table). Returns (mask_full_image, bg_rgb)."""
    h, w = img.shape[:2]
    u0, v0, u1, v1 = [int(round(x)) for x in roi]
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, w), min(v1, h)
    sub = img[v0:v1, u0:u1].astype(np.int32)
    if bg_rgb is None:
        border = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]])
        bg_rgb = np.median(border, axis=0)
    d = np.abs(sub - np.asarray(bg_rgb)[None, None, :]).sum(axis=2)
    m = np.zeros((h, w), bool)
    m[v0:v1, u0:u1] = d > thr
    return m, [float(x) for x in bg_rgb]
