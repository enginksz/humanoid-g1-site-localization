"""Image front end in pure numpy: image rendering, Shi-Tomasi detection, pyramidal-free Lucas-Kanade tracking.

Each 3D landmark is rendered as a Gaussian blob with a landmark-specific sinusoidal texture, evaluated analytically at
sub-pixel positions, on top of smooth background noise plus pixel noise. Features are detected and tracked from the
*pixels only* (no landmark ids), with a forward-backward check, so the track errors (drift, lost tracks, wrong
associations at overlaps) are produced by an actual tracker instead of being assumed.

  frames = track_sequence(data)   # same format as data["frames"]: [(t, ids, uv_px), ...]
"""
from __future__ import annotations

import numpy as np

from vio_sim import CAM, P_BC, R_BC

W, H = CAM["w"], CAM["h"]


def render(lm, tex, Rwb, pwb, rng, blind=False, noise=2.0):
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.full((H, W), 110.0)
    # low-frequency background so that nothing is perfectly flat
    bg = rng.normal(0, 1, (H // 32 + 2, W // 32 + 2))
    img += 6 * np.kron(bg, np.ones((32, 32)))[:H, :W]
    if not blind:
        Rwc = Rwb @ R_BC
        pwc = pwb + Rwb @ P_BC
        pc = (lm - pwc) @ Rwc
        z = pc[:, 2]
        ok = z > 0.4
        u = np.where(ok, CAM["fx"] * pc[:, 0] / np.where(ok, z, 1) + CAM["cx"], -999)
        v = np.where(ok, CAM["fy"] * pc[:, 1] / np.where(ok, z, 1) + CAM["cy"], -999)
        ok &= (u > 6) & (u < W - 6) & (v > 6) & (v < H - 6) & (z < 14)
        r = 5
        d = np.arange(-r, r + 1)
        for i in np.nonzero(ok)[0]:
            ui, vi = int(round(u[i])), int(round(v[i]))
            dx = xx[vi - r:vi + r + 1, ui - r:ui + r + 1] - u[i]
            dy = yy[vi - r:vi + r + 1, ui - r:ui + r + 1] - v[i]
            a, kx, ky, ph = tex[i]
            g = np.exp(-(dx * dx + dy * dy) / (2 * 2.0 ** 2))
            img[vi - r:vi + r + 1, ui - r:ui + r + 1] += a * g * (0.55 + 0.45 * np.cos(kx * dx + ky * dy + ph))
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255)


def _box(a, r):
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r))), 0), 1)
    return c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1] + c[:-2 * r - 1, :-2 * r - 1]


def detect(img, existing, n_max, cell=40, min_dist=12):
    g = img
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2
    gy[1:-1] = (g[2:] - g[:-2]) / 2
    sxx, syy, sxy = _box(gx * gx, 3), _box(gy * gy, 3), _box(gx * gy, 3)
    lam = 0.5 * (sxx + syy) - np.sqrt(0.25 * (sxx - syy) ** 2 + sxy ** 2)     # smaller eigenvalue
    lam[:10] = lam[-10:] = 0
    lam[:, :10] = lam[:, -10:] = 0
    occ = np.zeros((H // cell + 1, W // cell + 1), int)
    for x, y in existing:
        occ[int(y) // cell, int(x) // cell] += 1
    thr = max(np.percentile(lam, 99.0), 1e-6)
    out = []
    per_cell = max(1, int(np.ceil(n_max / ((H // cell) * (W // cell)))) + 1)
    mask = np.zeros((H, W), bool)
    for x, y in existing:
        mask[max(0, int(y) - min_dist):int(y) + min_dist, max(0, int(x) - min_dist):int(x) + min_dist] = True
    for cy in range(0, H, cell):
        for cx in range(0, W, cell):
            need = per_cell - occ[cy // cell, cx // cell]
            if need <= 0:
                continue
            blk = np.where(mask[cy:cy + cell, cx:cx + cell], 0, lam[cy:cy + cell, cx:cx + cell])
            for _ in range(need):
                j = np.argmax(blk)
                if blk.flat[j] < 0.15 * thr:
                    break
                by, bx = divmod(j, blk.shape[1])
                x, y = cx + bx, cy + by
                out.append((x, y))
                blk[max(0, by - min_dist):by + min_dist, max(0, bx - min_dist):bx + min_dist] = 0
                # keep neighbouring cells from picking a corner one pixel across the boundary
                mask[max(0, y - min_dist):y + min_dist, max(0, x - min_dist):x + min_dist] = True
    return out


def _patch(img, pts, r):
    H, W = img.shape
    d = np.arange(-r, r + 1)
    ys = pts[:, 1, None, None] + d[None, :, None]
    xs = pts[:, 0, None, None] + d[None, None, :]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    x0 = np.clip(x0, 0, W - 2); y0 = np.clip(y0, 0, H - 2)
    x0 = np.broadcast_to(x0, (len(pts), 2 * r + 1, 2 * r + 1)); y0 = np.broadcast_to(y0, x0.shape)
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1] +
            (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def _down(img):
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def lk(img0, img1, p0, p1_init, levels=3):
    """Pyramidal Lucas-Kanade (coarse-to-fine) for many points at once."""
    pyr0, pyr1 = [img0], [img1]
    for _ in range(levels - 1):
        pyr0.append(_down(pyr0[-1])); pyr1.append(_down(pyr1[-1]))
    guess = (p1_init - p0).astype(float)
    for lv in range(levels - 1, -1, -1):
        s = 2.0 ** lv
        p, err, ok = _lk_level(pyr0[lv], pyr1[lv], p0 / s, p0 / s + guess / s)
        guess = (p - p0 / s) * s
    return p0 + guess, err, ok


def _lk_level(img0, img1, p0, p1_init, r=7, iters=10):
    H, W = img1.shape
    gx = np.zeros_like(img1); gy = np.zeros_like(img1)
    gx[:, 1:-1] = (img1[:, 2:] - img1[:, :-2]) / 2
    gy[1:-1] = (img1[2:] - img1[:-2]) / 2
    T = _patch(img0, p0, r)
    p = p1_init.copy()
    for _ in range(iters):
        I = _patch(img1, p, r)
        Ix, Iy = _patch(gx, p, r), _patch(gy, p, r)
        e = (T - I)
        A = np.stack([(Ix * Ix).sum((1, 2)), (Ix * Iy).sum((1, 2)), (Iy * Iy).sum((1, 2))], 1)
        b = np.stack([(Ix * e).sum((1, 2)), (Iy * e).sum((1, 2))], 1)
        det = A[:, 0] * A[:, 2] - A[:, 1] ** 2
        good = det > 1e-3
        dx = np.where(good, (A[:, 2] * b[:, 0] - A[:, 1] * b[:, 1]) / np.where(good, det, 1), 0)
        dy = np.where(good, (A[:, 0] * b[:, 1] - A[:, 1] * b[:, 0]) / np.where(good, det, 1), 0)
        step = np.stack([dx, dy], 1)
        step = np.clip(step, -3, 3)
        p += step
    err = np.abs(T - _patch(img1, p, r)).mean((1, 2))
    return p, err, det > 1e-3


def track_sequence(data, n_feat=150, seed=0, density=1.0, verbose=False):
    rng = np.random.default_rng(seed + 1000)
    lm = data["landmarks"]
    if density < 1.0:
        lm = lm[rng.random(len(lm)) < density]
    tex = np.stack([rng.uniform(70, 140, len(lm)), rng.uniform(-1.2, 1.2, len(lm)),
                    rng.uniform(-1.2, 1.2, len(lm)), rng.uniform(0, 6.28, len(lm))], 1)
    blk = {"blackout": (25.0, 35.0)}.get(data["scenario"])
    prev = None
    pts = np.zeros((0, 2)); ids = np.zeros(0, int)
    nid = 0
    frames = []
    for ci, (k, fr) in enumerate(zip(data["cam_k"], data["frames"])):
        t = fr[0]
        Rwb, pwb = data["gt_R"][ci], data["gt_p"][ci]
        blind = blk is not None and blk[0] <= t < blk[1]
        img = render(lm, tex, Rwb, pwb, rng, blind)
        if prev is not None and len(pts):
            # predict by zero motion (20 Hz); LK refines, forward-backward rejects wrong tracks
            new, err, ok = lk(prev, img, pts, pts)
            back, _, ok2 = lk(img, prev, new, new)
            fb = np.linalg.norm(back - pts, axis=1)
            inb = (new[:, 0] > 8) & (new[:, 0] < W - 8) & (new[:, 1] > 8) & (new[:, 1] < H - 8)
            keep = ok & ok2 & (fb < 0.7) & (err < 14) & inb
            pts, ids = new[keep], ids[keep]
        if len(pts) < n_feat:
            for x, y in detect(img, pts, n_feat)[:n_feat - len(pts)]:
                pts = np.vstack([pts, [x, y]]); ids = np.append(ids, nid); nid += 1
        frames.append((t, ids.copy(), pts.copy()))
        prev = img
        if verbose and ci % 100 == 0:
            print(f"  frontend frame {ci}: {len(pts)} tracks", flush=True)
    return frames
