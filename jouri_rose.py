import math
import select
import shutil
import sys
import time
import numpy as np

try:
    import termios
    import tty
    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False

TAU = 2.0 * math.pi
GOLDEN_ANGLE = 2.399963229728653


# ============================================================
# True Velvet Rose Palettes (Rich Deep Red — No Pink Washout)
# ============================================================
PALETTES = [
    {
        "name": "ROYAL JOURI",
        "core":    (0.032, 0.001, 0.002),  # Pitch-deep oxblood crevices
        "mid":     (0.640, 0.007, 0.011),  # Pure blood-crimson petals
        "velvet":  (1.180, 0.038, 0.034),  # Retro-reflective scarlet sheen
        "edge":    (1.650, 0.155, 0.095),  # Crisp rolled-lip catchlight
        "subsurf": (0.880, 0.022, 0.016),  # Warm backlit ruby glow
        "smoke":   (0.360, 0.028, 0.038),
        "bg":      (0.014, 0.003, 0.005),
        "ember":   (1.550, 0.480, 0.220),
        "petal_f": (0.780, 0.015, 0.020),
    },
    {
        "name": "BLACK BACCARA",
        "core":    (0.015, 0.000, 0.002),
        "mid":     (0.360, 0.004, 0.012),
        "velvet":  (1.050, 0.035, 0.068),
        "edge":    (1.550, 0.140, 0.170),
        "subsurf": (0.700, 0.015, 0.035),
        "smoke":   (0.240, 0.018, 0.042),
        "bg":      (0.008, 0.002, 0.005),
        "ember":   (1.450, 0.280, 0.360),
        "petal_f": (0.520, 0.010, 0.024),
    },
    {
        "name": "MOLTEN GOLD",
        "core":    (0.080, 0.020, 0.002),
        "mid":     (0.840, 0.340, 0.032),
        "velvet":  (1.380, 0.820, 0.190),
        "edge":    (1.750, 1.320, 0.540),
        "subsurf": (1.050, 0.450, 0.055),
        "smoke":   (0.380, 0.190, 0.045),
        "bg":      (0.015, 0.008, 0.003),
        "ember":   (1.600, 1.050, 0.380),
        "petal_f": (0.920, 0.400, 0.050),
    },
    {
        "name": "MIDNIGHT SAPPHIRE",
        "core":    (0.008, 0.016, 0.085),
        "mid":     (0.035, 0.220, 0.780),
        "velvet":  (0.240, 0.720, 1.450),
        "edge":    (0.650, 1.250, 1.750),
        "subsurf": (0.100, 0.460, 1.100),
        "smoke":   (0.060, 0.180, 0.380),
        "bg":      (0.004, 0.008, 0.018),
        "ember":   (0.550, 1.150, 1.550),
        "petal_f": (0.080, 0.340, 0.920),
    },
]


# ============================================================
# Safe Math & Half-Res Fast Separable Bloom
# ============================================================
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_in_out_cubic(t):
    t = max(0.0, min(1.0, float(t)))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) * 0.5


def spike(x, p=3.0):
    return np.power(np.clip(x, 0.0, 1.0), p)


def rot_xyz(pitch, yaw, roll):
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


def compute_normals(grid):
    ds = np.gradient(grid, axis=0)
    du = np.gradient(grid, axis=1)
    n = np.cross(ds, du)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)


def box_blur_1d(arr, r, axis):
    if r <= 0:
        return arr
    k = 2 * r + 1
    pw = [(0, 0)] * arr.ndim
    pw[axis] = (r, r)
    padded = np.pad(arr, pw, mode="edge")
    zs = list(padded.shape)
    zs[axis] = 1
    cs = np.cumsum(np.concatenate([np.zeros(zs, dtype=arr.dtype), padded], axis=axis), axis=axis)
    hi = [slice(None)] * arr.ndim
    lo = [slice(None)] * arr.ndim
    hi[axis] = slice(k, None)
    lo[axis] = slice(0, -k)
    return (cs[tuple(hi)] - cs[tuple(lo)]) / float(k)


def fast_bloom_halfres(img, r_half=3, passes=2):
    """4x faster smooth optical bloom via 2x2 antialiased downsample -> separable blur -> upscale."""
    h, w, _ = img.shape
    hh, hw = h // 2, w // 2
    if hh < 8 or hw < 8:
        return img
    small = img[:hh * 2, :hw * 2].reshape(hh, 2, hw, 2, 3).mean(axis=(1, 3))
    r = max(1, min(r_half, min(hh, hw) // 4))
    out = small
    for _ in range(passes):
        out = box_blur_1d(out, r, axis=0)
        out = box_blur_1d(out, r, axis=1)
    up = np.repeat(np.repeat(out, 2, axis=0), 2, axis=1)
    if up.shape[0] < h or up.shape[1] < w:
        res = np.zeros_like(img)
        res[:up.shape[0], :up.shape[1]] = up
        return res
    return up[:h, :w]


# ============================================================
# 1. Pre-Baked 48-Petal High-Contrast Botanical Jouri Rose
# ============================================================
class RoseAsset:
    """
    Material IDs: 0 = Velvet Petal, 1 = Foliage/Stem/Sepal, 2 = Thorn, 3 = Water Dewdrop
    """

    def __init__(self, n_petals=48, seed=42):
        rng = np.random.default_rng(seed)

        p0_list, p1_list = [], []
        n0_list, n1_list = [], []
        ao_list, rim_list, edge_list, vein_list = [], [], [], []
        mat_list, delay_list = [], []

        # --- A. 48 Golden-Angle Spiral Jouri Petals ---
        ns, nu = 28, 18
        s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[:, None]
        u = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[None, :]

        s_safe = np.maximum(s, 0.0)
        w_s = (0.20 + 0.80 * np.sin(0.5 * math.pi * (s_safe ** 0.64))) * (1.0 - 0.14 * (s_safe ** 4.0))
        arch_top = 1.0 - 0.18 * (u ** 2) * (0.28 + 0.72 * s)
        lip = smoothstep(0.50, 1.0, s)
        lip_sq = lip * lip
        sharp_edge = smoothstep(0.84, 1.0, s) * (0.65 + 0.35 * np.abs(u))

        dew_anchors = []

        for i in range(n_petals):
            p = i / float(n_petals - 1)  # 0 = tight spiral heart, 1 = broad outer petals
            theta = i * GOLDEN_ANGLE + rng.uniform(-0.035, 0.035)
            ph = rng.uniform(0.0, TAU)
            size_j = rng.uniform(0.96, 1.04)

            half_ang = (0.88 - 0.25 * p) * w_s
            phi = theta + u * half_ang + 0.18 * (1.0 - p) * s
            ruffle = 0.012 * (0.3 + 0.7 * p) * lip * np.sin(4.5 * u + ph)

            # ---- CLOSED ROSEBUD STATE ----
            r_c = (0.020 + 0.155 * (p ** 1.15)) + (0.035 + 0.115 * p) * np.sin(math.pi * (0.10 + 0.84 * s))
            y_c = 0.045 * (1.0 - p) + (0.35 + 0.16 * p) * size_j * s * arch_top
            g0 = np.stack([r_c * np.cos(phi), y_c, r_c * np.sin(phi)], axis=-1)

            # ---- FULL BLOOMED JOURI ROSE STATE ----
            base_r = 0.022 + 0.140 * (p ** 1.10)
            flare_r = (0.045 + 0.500 * (p ** 1.24)) * (s_safe ** 0.88)
            # Signature outward-rolled rim + classic rose star-point tip
            curl_r = (0.018 + 0.265 * (p ** 1.05)) * (lip ** 1.65) * (0.60 + 0.60 * (u ** 2))
            star_tip = 0.070 * (0.25 + 0.75 * p) * lip_sq * np.exp(-((u / 0.34) ** 2))
            r_o = (base_r + flare_r + curl_r + star_tip + ruffle) * size_j

            h_o = (0.39 + 0.24 * (p ** 0.70)) * size_j
            droop = (0.02 + 0.33 * (p ** 1.50)) * (s_safe ** 1.55) + (0.02 + 0.15 * p) * (lip ** 2.2) * (0.45 + 0.65 * (u ** 2))
            y_o = 0.055 * (1.0 - p) + h_o * s * arch_top - droop + ruffle * 0.45
            g1 = np.stack([r_o * np.cos(phi), y_o, r_o * np.sin(phi)], axis=-1)

            n0 = compute_normals(g0)
            n1 = compute_normals(g1)

            out_dir = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], axis=-1)
            if np.mean(np.sum(n1 * out_dir, axis=-1)) < 0.0:
                n0 = -n0
                n1 = -n1

            if i >= int(n_petals * 0.42) and (i % 3 == 0) and len(dew_anchors) < 16:
                si = int(rng.integers(15, 24))
                ui = int(rng.integers(4, 14))
                dew_anchors.append((g0[si, ui], n0[si, ui], g1[si, ui], n1[si, ui], 1.0 - p))

            # Strong crevice ambient occlusion -> makes every spiral layer razor-distinct!
            ao = (0.06 + 0.94 * np.power(s_safe, 1.35)) * (0.20 + 0.80 * (p ** 0.65))
            ao = np.broadcast_to(ao, (ns, nu)).reshape(-1)
            rim_w = np.broadcast_to(lip * (0.45 + 0.55 * (u ** 2)), (ns, nu)).reshape(-1)
            edg_w = np.broadcast_to(sharp_edge * (0.35 + 0.65 * p), (ns, nu)).reshape(-1)
            veins = np.broadcast_to(0.055 * np.sin(24.0 * u + p * 7.0) * (1.0 - 0.35 * s), (ns, nu)).reshape(-1)

            delay = 0.72 * ((1.0 - p) ** 1.15)
            cnt = ns * nu

            p0_list.append(g0.reshape(-1, 3)); p1_list.append(g1.reshape(-1, 3))
            n0_list.append(n0.reshape(-1, 3)); n1_list.append(n1.reshape(-1, 3))
            ao_list.append(ao.astype(np.float32))
            rim_list.append(rim_w.astype(np.float32))
            edge_list.append(edg_w.astype(np.float32))
            vein_list.append(veins.astype(np.float32))
            mat_list.append(np.zeros(cnt, dtype=np.int8))
            delay_list.append(np.full(cnt, delay, dtype=np.float32))

        # --- B. 16 Glistening Crystal Dewdrops ---
        du_g = np.linspace(0.0, math.pi, 7, dtype=np.float32)[:, None]
        dv_g = np.linspace(0.0, TAU, 8, dtype=np.float32)[None, :]
        sx = np.sin(du_g) * np.cos(dv_g)
        sy = np.cos(du_g)
        sz = np.sin(du_g) * np.sin(dv_g)
        sph_n = np.stack([sx, np.broadcast_to(sy, sx.shape), sz], axis=-1).reshape(-1, 3)

        for pos0, nm0, pos1, nm1, dly_p in dew_anchors:
            rad = rng.uniform(0.012, 0.020)
            d0 = pos0 + nm0 * (rad * 0.55) + sph_n * rad
            d1 = pos1 + nm1 * (rad * 0.55) + sph_n * rad
            cnt = len(sph_n)
            p0_list.append(d0); p1_list.append(d1)
            n0_list.append(sph_n); n1_list.append(sph_n)
            ao_list.append(np.ones(cnt, dtype=np.float32))
            rim_list.append(np.ones(cnt, dtype=np.float32))
            edge_list.append(np.ones(cnt, dtype=np.float32))
            vein_list.append(np.zeros(cnt, dtype=np.float32))
            mat_list.append(np.full(cnt, 3, dtype=np.int8))
            delay_list.append(np.full(cnt, 0.72 * (dly_p ** 1.15), dtype=np.float32))

        # --- C. Swollen Green Receptacle ---
        rs = np.linspace(0.0, 1.0, 12, dtype=np.float32)[:, None]
        rp = np.linspace(0.0, TAU, 16, dtype=np.float32)[None, :]
        r_rec = 0.036 + 0.088 * np.power(np.maximum(0.0, np.sin(math.pi * (rs ** 0.75))), 0.8)
        y_rec = -0.17 + 0.21 * rs
        g_rec = np.stack([r_rec * np.cos(rp), np.broadcast_to(y_rec, (12, 16)), r_rec * np.sin(rp)], axis=-1)
        n_rec = compute_normals(g_rec)
        rec_out = np.stack([np.cos(rp), np.zeros_like(rp), np.sin(rp)], axis=-1)
        if np.mean(np.sum(n_rec * rec_out, axis=-1)) < 0.0:
            n_rec = -n_rec
        cnt = 12 * 16
        p0_list.append(g_rec.reshape(-1, 3)); p1_list.append(g_rec.reshape(-1, 3))
        n0_list.append(n_rec.reshape(-1, 3)); n1_list.append(n_rec.reshape(-1, 3))
        ao_list.append(np.full(cnt, 0.75, dtype=np.float32))
        rim_list.append(np.zeros(cnt, dtype=np.float32))
        edge_list.append(np.zeros(cnt, dtype=np.float32))
        vein_list.append(np.zeros(cnt, dtype=np.float32))
        mat_list.append(np.ones(cnt, dtype=np.int8))
        delay_list.append(np.zeros(cnt, dtype=np.float32))

        # --- D. 5 Peeling Calyx Sepals ---
        ss = np.linspace(0.0, 1.0, 18, dtype=np.float32)[:, None]
        su = np.linspace(-1.0, 1.0, 8, dtype=np.float32)[None, :]
        sep_w = 0.088 * np.power(np.maximum(0.0, np.sin(math.pi * (0.15 + 0.85 * ss))), 0.7) * (1.0 - 0.55 * ss)
        for k in range(5):
            ang = TAU * k / 5.0 + 0.25
            r_sc = 0.115 + 0.145 * np.sin(math.pi * (0.12 + 0.78 * ss))
            y_sc = -0.02 + 0.43 * ss
            r_so = 0.115 + 0.37 * ss + 0.14 * (ss ** 2)
            y_so = -0.02 + 0.06 * ss - 0.36 * (ss ** 1.9)

            ct, st = math.cos(ang), math.sin(ang)
            tx, tz = -st, ct
            g_sc = np.stack([r_sc * ct + su * sep_w * tx, np.broadcast_to(y_sc, (18, 8)), r_sc * st + su * sep_w * tz], axis=-1)
            g_so = np.stack([r_so * ct + su * sep_w * tx, np.broadcast_to(y_so, (18, 8)), r_so * st + su * sep_w * tz], axis=-1)
            n_sc, n_so = compute_normals(g_sc), compute_normals(g_so)
            cnt = 18 * 8
            p0_list.append(g_sc.reshape(-1, 3)); p1_list.append(g_so.reshape(-1, 3))
            n0_list.append(n_sc.reshape(-1, 3)); n1_list.append(n_so.reshape(-1, 3))
            ao_list.append(np.broadcast_to(0.55 + 0.45 * ss, (18, 8)).reshape(-1).astype(np.float32))
            rim_list.append(np.broadcast_to(np.abs(su) * 0.4, (18, 8)).reshape(-1).astype(np.float32))
            edge_list.append(np.zeros(cnt, dtype=np.float32))
            vein_list.append(np.zeros(cnt, dtype=np.float32))
            mat_list.append(np.ones(cnt, dtype=np.int8))
            delay_list.append(np.full(cnt, -0.15, dtype=np.float32))

        # --- E. S-Curved Woody Stem ---
        st_t = np.linspace(0.0, 1.0, 68, dtype=np.float32)[:, None]
        st_p = np.linspace(0.0, TAU, 10, dtype=np.float32)[None, :]
        stem_y = -0.16 - 1.55 * st_t
        stem_x = 0.09 * np.sin(3.2 * st_t)
        stem_z = 0.06 * np.cos(2.6 * st_t) - 0.06
        stem_r = 0.036 * (1.0 + 0.25 * st_t)

        gx = stem_x + stem_r * np.cos(st_p)
        gy = np.broadcast_to(stem_y, (68, 10))
        gz = stem_z + stem_r * np.sin(st_p)
        g_st = np.stack([gx, gy, gz], axis=-1)
        n_st = np.broadcast_to(np.stack([np.cos(st_p), np.zeros_like(st_p), np.sin(st_p)], axis=-1), (68, 10, 3))
        cnt = 68 * 10
        p0_list.append(g_st.reshape(-1, 3)); p1_list.append(g_st.reshape(-1, 3))
        n0_list.append(n_st.reshape(-1, 3)); n1_list.append(n_st.reshape(-1, 3))
        ao_list.append(np.broadcast_to(0.85 - 0.35 * st_t, (68, 10)).reshape(-1).astype(np.float32))
        rim_list.append(np.zeros(cnt, dtype=np.float32))
        edge_list.append(np.zeros(cnt, dtype=np.float32))
        vein_list.append(np.zeros(cnt, dtype=np.float32))
        mat_list.append(np.ones(cnt, dtype=np.int8))
        delay_list.append(np.zeros(cnt, dtype=np.float32))

        # --- F. 7 Sharp Curved 3D Rose Thorns ---
        ts = np.linspace(0.0, 1.0, 10, dtype=np.float32)[:, None]
        tp = np.linspace(0.0, TAU, 8, dtype=np.float32)[None, :]
        tr = 0.023 * np.power(np.maximum(0.0, 1.0 - ts), 1.35)
        for k, frac in enumerate((0.14, 0.27, 0.40, 0.53, 0.66, 0.78, 0.89)):
            ang = k * 2.25 + 0.5
            sy0 = -0.16 - 1.55 * frac
            sx0 = 0.09 * math.sin(3.2 * frac)
            sz0 = 0.06 * math.cos(2.6 * frac) - 0.06
            sr0 = 0.036 * (1.0 + 0.25 * frac)

            ct, st_a = math.cos(ang), math.sin(ang)
            reach = sr0 * 0.85 + 0.090 * ts
            hook_y = -0.050 * (ts ** 1.75)
            tx_c = sx0 + reach * ct + tr * (-st_a * np.cos(tp))
            ty_c = sy0 + hook_y + tr * np.sin(tp)
            tz_c = sz0 + reach * st_a + tr * (ct * np.cos(tp))
            g_th = np.stack([tx_c, ty_c, tz_c], axis=-1)
            n_th = compute_normals(g_th)
            cnt = 10 * 8
            p0_list.append(g_th.reshape(-1, 3)); p1_list.append(g_th.reshape(-1, 3))
            n0_list.append(n_th.reshape(-1, 3)); n1_list.append(n_th.reshape(-1, 3))
            ao_list.append(np.broadcast_to(0.65 + 0.35 * ts, (10, 8)).reshape(-1).astype(np.float32))
            rim_list.append(np.broadcast_to(ts, (10, 8)).reshape(-1).astype(np.float32))
            edge_list.append(np.zeros(cnt, dtype=np.float32))
            vein_list.append(np.zeros(cnt, dtype=np.float32))
            mat_list.append(np.full(cnt, 2, dtype=np.int8))
            delay_list.append(np.zeros(cnt, dtype=np.float32))

        # --- G. 2 Compound Serrated Rose Leaves (6 Leaflets) ---
        ls = np.linspace(0.0, 1.0, 18, dtype=np.float32)[:, None]
        lu = np.linspace(-1.0, 1.0, 10, dtype=np.float32)[None, :]
        sin_ls = np.maximum(0.0, np.sin(math.pi * ls))
        serration = 1.0 + 0.09 * np.sin(24.0 * ls) * sin_ls
        lw_prof = np.power(np.maximum(0.0, np.sin(math.pi * (ls ** 0.72))), 0.75) * serration

        leaf_branches = [
            (0.28, (0.35, 0.25, -0.78)),
            (0.56, (0.32, -0.35, +0.82)),
        ]
        for frac, base_rot in leaf_branches:
            by = -0.16 - 1.55 * frac
            bx = 0.09 * math.sin(3.2 * frac)
            bz = 0.06 * math.cos(2.6 * frac) - 0.06
            sub_specs = [
                ((0.0, 0.0, 0.0), base_rot, 0.50, 0.150),
                ((0.0, -0.02, 0.0), (base_rot[0] + 0.22, base_rot[1] + 0.62, base_rot[2] * 0.75), 0.34, 0.110),
                ((0.0, -0.02, 0.0), (base_rot[0] - 0.18, base_rot[1] - 0.62, base_rot[2] * 0.75), 0.34, 0.110),
            ]
            for off, rot_a, llen, lwid in sub_specs:
                rmat = rot_xyz(*rot_a)
                lx = lu * lwid * lw_prof
                ly = np.broadcast_to(llen * ls, (18, 10))
                lz = -0.15 * llen * (ls ** 2.0) + 0.020 * np.abs(lu) * sin_ls
                gl = np.stack([lx, ly, lz], axis=-1)
                nl = compute_normals(gl).reshape(-1, 3) @ rmat.T
                pl = gl.reshape(-1, 3) @ rmat.T + np.array([bx + off[0], by + off[1], bz + off[2]], dtype=np.float32)

                base_pt = np.array([bx, by, bz], dtype=np.float32)
                pl_closed = base_pt + (pl - base_pt) * 0.35
                cnt = 18 * 10
                vein_l = np.broadcast_to(np.exp(-((lu / 0.18) ** 2)) * 0.35, (18, 10)).reshape(-1)
                edge_l = np.broadcast_to(smoothstep(0.75, 1.0, np.abs(lu)), (18, 10)).reshape(-1)
                p0_list.append(pl_closed); p1_list.append(pl)
                n0_list.append(nl); n1_list.append(nl)
                ao_list.append(np.broadcast_to(0.55 + 0.45 * (1.0 - ls * 0.35), (18, 10)).reshape(-1).astype(np.float32))
                rim_list.append(edge_l.astype(np.float32))
                edge_list.append(np.zeros(cnt, dtype=np.float32))
                vein_list.append(vein_l.astype(np.float32))
                mat_list.append(np.ones(cnt, dtype=np.int8))
                delay_list.append(np.full(cnt, -0.08, dtype=np.float32))

        self.p0 = np.vstack(p0_list).astype(np.float32)
        self.dp = (np.vstack(p1_list) - self.p0).astype(np.float32)
        self.n0 = np.vstack(n0_list).astype(np.float32)
        self.dn = (np.vstack(n1_list) - self.n0).astype(np.float32)
        self.ao = np.concatenate(ao_list).astype(np.float32)
        self.rim = np.concatenate(rim_list).astype(np.float32)
        self.edge = np.concatenate(edge_list).astype(np.float32)
        self.vein = np.concatenate(vein_list).astype(np.float32)
        self.mat = np.concatenate(mat_list)
        self.delay = np.concatenate(delay_list).astype(np.float32)

        self.m_petal = (self.mat == 0)
        self.m_foliage = (self.mat == 1)
        self.m_thorn = (self.mat == 2)
        self.m_dew = (self.mat == 3)

    def evaluate(self, bloom_t, t):
        w = smoothstep(0.0, 1.0, (bloom_t - self.delay) / 0.62)[:, None]
        pts = self.p0 + self.dp * w
        nrm = self.n0 + self.dn * w

        sway_w = np.clip((pts[:, 1] + 1.6) / 2.2, 0.0, 1.0)
        pts[:, 0] += 0.030 * math.sin(t * 1.12) * (sway_w ** 1.6)
        pts[:, 2] += 0.022 * math.cos(t * 0.90 + 0.6) * (sway_w ** 1.6)

        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-8)
        return pts, nrm


# ============================================================
# 2. Tumbling 3D Falling Rose Petals (NaN-Free!) & Embers
# ============================================================
class FallingPetals:
    def __init__(self, count=10, seed=99):
        rng = np.random.default_rng(seed)
        self.count = count
        s = np.linspace(0.0, 1.0, 9, dtype=np.float32)[:, None]
        u = np.linspace(-1.0, 1.0, 7, dtype=np.float32)[None, :]
        # Clamped sin >= 0 prevents float32 NaN at s = 1.0!
        w = 0.075 * np.power(np.maximum(0.0, np.sin(math.pi * (0.15 + 0.85 * s))), 0.6)
        lx = u * w
        ly = 0.11 * (s - 0.5) * (1.0 - 0.18 * (u ** 2))
        lz = 0.028 * (u ** 2) + 0.022 * ((s - 0.5) ** 2)
        g = np.stack([lx, ly, lz], axis=-1)
        self.base_p = g.reshape(-1, 3)
        self.base_n = compute_normals(g).reshape(-1, 3)

        self.x0 = rng.uniform(-1.35, 1.35, count).astype(np.float32)
        self.y0 = rng.uniform(-1.5, 1.6, count).astype(np.float32)
        self.z0 = rng.uniform(-1.25, 1.25, count).astype(np.float32)
        self.vy = rng.uniform(0.14, 0.28, count).astype(np.float32)
        self.spin = rng.uniform(0.6, 1.8, (count, 3)).astype(np.float32)
        self.ph = rng.uniform(0.0, TAU, count).astype(np.float32)

    def get_geometry(self, t, fade):
        if fade <= 0.02:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
        pts_all, nrm_all = [], []
        for i in range(self.count):
            y = 1.6 - ((self.y0[i] + self.vy[i] * t + 1.6) % 3.2)
            x = self.x0[i] + 0.28 * math.sin(t * 0.75 + self.ph[i])
            z = self.z0[i] + 0.28 * math.cos(t * 0.62 + self.ph[i] * 1.3)
            rm = rot_xyz(t * self.spin[i, 0] + self.ph[i], t * self.spin[i, 1], t * self.spin[i, 2])
            pts_all.append(self.base_p @ rm.T + np.array([x, y, z], dtype=np.float32))
            nrm_all.append(self.base_n @ rm.T)
        return np.vstack(pts_all), np.vstack(nrm_all)


class EmberField:
    def __init__(self, count=72, seed=55):
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, TAU, count).astype(np.float32)
        self.rad = rng.uniform(0.35, 2.20, count).astype(np.float32)
        self.y0 = rng.uniform(-1.8, 1.6, count).astype(np.float32)
        self.vy = rng.uniform(0.09, 0.26, count).astype(np.float32)
        self.va = rng.uniform(-0.28, 0.28, count).astype(np.float32)
        self.ph = rng.uniform(0.0, TAU, count).astype(np.float32)
        self.sz = rng.uniform(0.6, 1.5, count).astype(np.float32)

    def render(self, frame, depth_buf, cam_rot, cam_dist, target_y, t, pal):
        h, w, _ = frame.shape
        ang = self.ang + self.va * t
        r = self.rad + 0.12 * np.sin(t * 0.7 + self.ph)
        y = ((self.y0 + self.vy * t + 1.8) % 3.4) - 1.8
        pts = np.stack([r * np.cos(ang), y - target_y, r * np.sin(ang)], axis=-1) @ cam_rot.T
        z_depth = cam_dist - pts[:, 2]

        valid = z_depth > 0.35
        if not np.any(valid):
            return
        pts, z_depth = pts[valid], z_depth[valid]
        ph_v, sz_v, y_v = self.ph[valid], self.sz[valid], y[valid]

        fov = 0.92 * min(w, h * 1.05)
        inv_z = fov / z_depth
        px = np.round(w * 0.5 + pts[:, 0] * inv_z).astype(np.int32)
        py = np.round(h * 0.50 - pts[:, 1] * inv_z).astype(np.int32)

        tw = (0.35 + 0.65 * np.sin(t * 2.8 + ph_v)) * smoothstep(-1.8, -1.2, y_v) * (1.0 - smoothstep(1.1, 1.6, y_v))
        inten = tw * sz_v * np.clip(2.2 / z_depth, 0.35, 1.30)
        ec = pal["ember"]

        for i in range(len(px)):
            cx, cy, zd, val = int(px[i]), int(py[i]), float(z_depth[i]), float(inten[i])
            if val < 0.08 or cx < 1 or cx >= w - 1 or cy < 1 or cy >= h - 1:
                continue
            if zd > depth_buf[cy, cx] + 0.08:
                val *= 0.22
            frame[cy, cx, 0] += ec[0] * val
            frame[cy, cx, 1] += ec[1] * val
            frame[cy, cx, 2] += ec[2] * val
            hl = val * 0.30
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                frame[cy + dy, cx + dx, 0] += ec[0] * hl
                frame[cy + dy, cx + dx, 1] += ec[1] * hl
                frame[cy + dy, cx + dx, 2] += ec[2] * hl


# ============================================================
# 3. Half-Res Volumetric Mist Cache
# ============================================================
def trig_fbm(x, y, seed=0.0):
    val = np.zeros_like(x, dtype=np.float32)
    amp = 0.5
    freq = 1.28
    for i in range(3):
        ang = 0.78 * i + seed
        ca, sa = math.cos(ang), math.sin(ang)
        rx = x * ca - y * sa
        ry = x * sa + y * ca
        val += amp * np.sin(freq * rx + 0.68 * np.cos(freq * ry + i * 1.9 + seed))
        freq *= 1.85
        amp *= 0.52
    return 0.5 + 0.5 * np.tanh(val)


class MistCache:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.hw = max(20, (width + 1) // 2)
        self.hh = max(16, (height + 1) // 2)

        aspect = width / float(height)
        y_l = np.linspace(-1.2, 1.2, self.hh, dtype=np.float32)
        x_l = np.linspace(-1.2 * aspect, 1.2 * aspect, self.hw, dtype=np.float32)
        xx, yy = np.meshgrid(x_l, y_l)

        self.q1 = trig_fbm(xx * 0.90, yy * 0.90, seed=1.4)
        self.q2 = trig_fbm(xx * 0.90 + 2.3, yy * 0.90 - 1.6, seed=3.9)
        self.n0 = trig_fbm(xx * 1.20 + 0.75 * self.q1, yy * 1.20 + 0.75 * self.q2, seed=0.6)
        self.n1 = trig_fbm(xx * 1.60 - 0.65 * self.q2, yy * 1.60 + 0.65 * self.q1, seed=2.2)

        dist = np.sqrt((xx / max(aspect, 1.0)) ** 2 + (yy * 0.85) ** 2)
        self.vignette = 0.22 + 0.78 * (1.0 - smoothstep(0.32, 1.48, dist))
        self.halo = np.exp(-((xx * 0.85) ** 2 + (yy * 0.95) ** 2) * 1.45)

    def evaluate(self, phase, tint, halo_boost):
        c, s = math.cos(phase), math.sin(phase)
        a = TAU * 1.7 * self.n0 + 1.2 * (self.q1 * c + self.q2 * s) - phase
        b = TAU * 2.2 * self.n1 + 0.8 * (self.q2 * c - self.q1 * s) - 1.8 * phase

        ga = smoothstep(0.24, 0.95, 0.5 + 0.5 * np.cos(TAU * 1.35 * self.q1 + phase))
        gb = smoothstep(0.24, 0.95, 0.5 + 0.5 * np.cos(TAU * 1.65 * self.n1 - phase))

        wave = 0.5 + 0.5 * np.cos(a)
        veil = (0.5 + 0.5 * ga) * smoothstep(0.50, 0.95, wave)
        edge = (0.3 + 0.7 * ga) * np.exp(-(((wave - 0.55) / 0.085) ** 2))
        wisp = (0.2 + 0.8 * veil) * gb * spike(0.5 + 0.5 * np.cos(b), p=3.0)

        strength = (0.28 * veil + 0.34 * edge + 0.40 * wisp + 0.06 * self.n0) * self.vignette
        strength += self.halo * (0.18 + 0.14 * halo_boost)

        s_full = np.repeat(np.repeat(strength, 2, axis=0), 2, axis=1)[:self.h, :self.w]
        return np.stack([s_full * tint[0], s_full * tint[1], s_full * tint[2]], axis=-1)


# ============================================================
# 4. High-Contrast Velvet BRDF & 3D Z-Buffer Renderer
# ============================================================
def render_rose_scene(rose, pts, nrms, f_pts, f_nrms, cam_rot, cam_dist, target_y, width, height, pal, t):
    color_buf = np.zeros((height, width, 3), dtype=np.float32)
    depth_buf = np.full((height, width), 1e9, dtype=np.float32)

    p_rel = pts.copy()
    p_rel[:, 1] -= target_y
    p_cam = p_rel @ cam_rot.T
    n_cam = nrms @ cam_rot.T

    la = 0.35 * math.sin(t * 0.45)
    l_key = np.array([-0.48 * math.cos(la), 0.64, 0.60 + 0.15 * math.sin(la)], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_rim = np.array([0.52, 0.28, -0.80], dtype=np.float32)
    l_rim /= np.linalg.norm(l_rim)
    h_vec = l_key + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h_vec /= np.linalg.norm(h_vec)

    ndotl = np.abs(n_cam @ l_key)
    ndotv = np.abs(n_cam[:, 2])
    ndoth = np.abs(n_cam @ h_vec)
    back_lit = np.maximum(0.0, -(n_cam @ l_rim))

    fresnel = np.power(np.clip(1.0 - ndotv, 0.0, 1.0), 2.1)
    ao = rose.ao

    rgb = np.empty_like(pts)

    # --- Material 0: Deep Velvet Jouri Rose Petals ---
    mp = rose.m_petal
    core_c = np.array(pal["core"], dtype=np.float32)
    mid_c = np.array(pal["mid"], dtype=np.float32)
    vel_c = np.array(pal["velvet"], dtype=np.float32)
    edg_c = np.array(pal["edge"], dtype=np.float32)
    sub_c = np.array(pal["subsurf"], dtype=np.float32)

    t_grad = np.clip(ao[mp] + rose.vein[mp], 0.0, 1.0)[:, None]
    base_p = core_c * (1.0 - t_grad) + mid_c * t_grad
    diff_p = (0.16 + 0.96 * ndotl[mp]) * (0.22 + 0.78 * ao[mp])
    sheen_p = fresnel[mp] * (0.28 + 0.75 * rose.rim[mp]) * (0.22 + 0.78 * ao[mp])
    # Razor-crisp upper lip catchlight separates every spiral petal cleanly!
    lip_line = rose.edge[mp] * (0.35 + 0.65 * ndotl[mp])
    sss_p = back_lit[mp] * (0.20 + 0.50 * rose.rim[mp])
    rgb[mp] = (
        base_p * diff_p[:, None]
        + vel_c * sheen_p[:, None]
        + edg_c * (lip_line * 0.55)[:, None]
        + sub_c * sss_p[:, None]
    )

    # --- Material 1: Foliage (Stem, Receptacle, Sepals, Serrated Leaves) ---
    mf = rose.m_foliage
    f_albedo = np.stack([
        0.09 + 0.14 * rose.rim[mf] + 0.07 * rose.vein[mf],
        0.34 + 0.24 * rose.vein[mf] + 0.10 * ao[mf],
        0.12 + 0.06 * rose.vein[mf],
    ], axis=-1)
    f_diff = (0.24 + 0.86 * ndotl[mf]) * (0.45 + 0.55 * ao[mf])
    f_spec = np.power(ndoth[mf], 28.0) * 0.34
    rgb[mf] = f_albedo * f_diff[:, None] + f_spec[:, None] + fresnel[mf][:, None] * np.array([0.10, 0.32, 0.12], np.float32) * 0.32

    # --- Material 2: Woody Red-Tipped Thorns ---
    mt = rose.m_thorn
    th_tip = rose.rim[mt][:, None]
    th_col = np.array([0.22, 0.34, 0.13], np.float32) * (1.0 - th_tip) + np.array([0.58, 0.10, 0.08], np.float32) * th_tip
    rgb[mt] = th_col * (0.28 + 0.85 * ndotl[mt])[:, None] + (np.power(ndoth[mt], 24.0) * 0.28)[:, None]

    # --- Material 3: Crystal Dewdrops ---
    md = rose.m_dew
    dew_spec = np.power(ndoth[md], 42.0) * 2.10
    dew_rim = fresnel[md] * 0.90
    rgb[md] = (
        np.array([0.36, 0.42, 0.50], np.float32) * (0.35 + 0.65 * ndotl[md])[:, None]
        + np.array([0.95, 0.97, 1.00], np.float32) * (dew_spec + dew_rim)[:, None]
    )

    # --- Append Falling 3D Petals ---
    if f_pts.shape[0] > 0:
        fp_rel = f_pts.copy()
        fp_rel[:, 1] -= target_y
        fp_cam = fp_rel @ cam_rot.T
        fn_cam = f_nrms @ cam_rot.T
        f_ndotl = np.abs(fn_cam @ l_key)
        f_fres = np.power(np.clip(1.0 - np.abs(fn_cam[:, 2]), 0.0, 1.0), 1.9)
        pf_c = np.array(pal["petal_f"], dtype=np.float32)
        f_rgb = pf_c * (0.28 + 0.86 * f_ndotl)[:, None] + vel_c * (f_fres * 0.55)[:, None]

        p_cam = np.vstack([p_cam, fp_cam])
        rgb = np.vstack([rgb, f_rgb])

    z_depth = cam_dist - p_cam[:, 2]
    in_front = z_depth > 0.30
    if not np.any(in_front):
        return color_buf, depth_buf

    p_cam, z_depth, rgb = p_cam[in_front], z_depth[in_front], rgb[in_front]

    fov = 0.92 * min(width, height * 1.05)
    inv_z = fov / z_depth
    px = np.round(width * 0.5 + p_cam[:, 0] * inv_z).astype(np.int32)
    py = np.round(height * 0.50 - p_cam[:, 1] * inv_z).astype(np.int32)

    on_screen = (px >= -1) & (px < width) & (py >= -1) & (py < height)
    px, py, z_depth, rgb = px[on_screen], py[on_screen], z_depth[on_screen], rgb[on_screen]
    if px.size == 0:
        return color_buf, depth_buf

    if cam_dist > 3.6:
        splats = ((0, 0), (0, 1))
    elif cam_dist > 2.35:
        splats = ((0, 0), (0, 1), (1, 0))
    else:
        splats = ((0, 0), (0, 1), (1, 0), (1, 1))

    order = np.argsort(-z_depth)
    px, py, z_depth, rgb = px[order], py[order], z_depth[order], rgb[order]

    for dy, dx in splats:
        x2 = px + dx
        y2 = py + dy
        valid = (x2 >= 0) & (x2 < width) & (y2 >= 0) & (y2 < height)
        x2, y2, z2, c2 = x2[valid], y2[valid], z_depth[valid], rgb[valid]

        closer = z2 <= depth_buf[y2, x2]
        x2, y2, z2, c2 = x2[closer], y2[closer], z2[closer], c2[closer]
        depth_buf[y2, x2] = z2
        color_buf[y2, x2] = c2

    return color_buf, depth_buf


# ============================================================
# 5. Cached TrueColor ANSI Encoder
# ============================================================
class FastAnsiEncoder:
    def __init__(self):
        self.fg_cache = {}
        self.bg_cache = {}

    def _fg(self, c):
        s = self.fg_cache.get(c)
        if s is None:
            s = f"\033[38;2;{(c >> 16) & 255};{(c >> 8) & 255};{c & 255}m"
            self.fg_cache[c] = s
        return s

    def _bg(self, c):
        s = self.bg_cache.get(c)
        if s is None:
            s = f"\033[48;2;{(c >> 16) & 255};{(c >> 8) & 255};{c & 255}m"
            self.bg_cache[c] = s
        return s

    def encode(self, frame_u8, status_text):
        h, w, _ = frame_u8.shape
        q = frame_u8 & 248
        packed = (
            (q[:, :, 0].astype(np.int32) << 16)
            | (q[:, :, 1].astype(np.int32) << 8)
            | q[:, :, 2].astype(np.int32)
        ).tolist()

        fg_get, bg_get = self._fg, self._bg
        out = ["\033[?2026h\033[H"]

        for t_row, b_row in zip(packed[0::2], packed[1::2]):
            parts = []
            append = parts.append
            last_fg = -1
            last_bg = -1
            for fg, bg in zip(t_row, b_row):
                if fg == bg:
                    if bg != last_bg:
                        append(bg_get(bg))
                        last_bg = bg
                    append(" ")
                else:
                    if fg != last_fg:
                        append(fg_get(fg))
                        last_fg = fg
                    if bg != last_bg:
                        append(bg_get(bg))
                        last_bg = bg
                    append("▀")
            append("\033[0m")
            out.append("".join(parts))

        bar = status_text[:w].ljust(w)
        out.append(f"\033[38;2;240;175;180;48;2;14;4;6m{bar}\033[0m\033[?2026l")
        return "\n".join(out)


def poll_key():
    if not HAS_TERMIOS or not sys.stdin.isatty():
        return None
    r, _, _ = select.select([sys.stdin], [], [], 0)
    return sys.stdin.read(1) if r else None


# ============================================================
# 6. Main Cinematic Loop
# ============================================================
def main():
    sys.stdout.write("\033[?1049h\033[?25l\033[2J\033[H")
    sys.stdout.write("\033[38;2;230;45;55m  ✿ Sculpting 48-petal Royal Jouri Rose...\033[0m")
    sys.stdout.flush()

    rose = RoseAsset(n_petals=48, seed=42)
    falling = FallingPetals(count=10, seed=99)
    embers = EmberField(count=76, seed=55)
    encoder = FastAnsiEncoder()
    mist = None

    pal_idx = 0
    cam_mode = 0
    cam_names = ("CINEMA", "MACRO", "360°")
    paused = False
    bloom_on = True

    sim_t = 0.0
    fps_smooth = 55.0

    old_term = None
    if HAS_TERMIOS and sys.stdin.isatty():
        old_term = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())

    prev_wall = time.perf_counter()

    try:
        while True:
            now = time.perf_counter()
            dt = min(max(now - prev_wall, 1e-4), 0.1)
            prev_wall = now
            fps_smooth = 0.88 * fps_smooth + 0.12 * (1.0 / dt)

            key = poll_key()
            if key:
                k = key.lower()
                if k == "q":
                    break
                elif k == " ":
                    paused = not paused
                elif k == "r":
                    sim_t = 0.0
                    cam_mode = 0
                    paused = False
                elif k == "c":
                    pal_idx = (pal_idx + 1) % len(PALETTES)
                elif k == "v":
                    cam_mode = (cam_mode + 1) % 3
                elif k == "b":
                    bloom_on = not bloom_on

            if not paused:
                sim_t += dt

            pal = PALETTES[pal_idx]
            cols, rows = shutil.get_terminal_size((120, 38))
            W = max(48, cols)
            H = max(18, rows - 1) * 2

            if mist is None or mist.w != W or mist.h != H:
                sys.stdout.write("\033[2J")
                mist = MistCache(W, H)

            t = sim_t
            approach = ease_in_out_cubic(t / 4.4)
            bloom_t = float(smoothstep(1.2, 6.8, t)) * 1.48

            if cam_mode == 0:
                # CINEMA: Sweeping approach from far away -> heroic 3/4 spiral view
                cam_dist = 8.20 - 6.05 * approach + 0.18 * math.sin(max(0.0, t - 4.4) * 0.42)
                cam_yaw = -1.25 * (1.0 - approach) + max(0.0, t - 3.4) * 0.34
                cam_pitch = -0.10 * (1.0 - approach) + 0.58 * approach + 0.16 * math.sin(max(0.0, t - 4.4) * 0.32)
                cam_roll = 0.05 * math.sin(t * 0.38)
                target_y = -0.35 * (1.0 - approach) + 0.16 * approach
            elif cam_mode == 1:
                # MACRO HEART: Extreme close-up into the spiral crimson whirlpool
                cam_dist = 1.45 + 0.10 * math.sin(t * 0.55)
                cam_yaw = t * 0.28
                cam_pitch = 0.96 + 0.10 * math.cos(t * 0.40)
                cam_roll = 0.04 * math.sin(t * 0.5)
                target_y = 0.32
            else:
                # 360° HERO ORBIT: Full silhouette with thorny stem & serrated leaves
                cam_dist = 2.55
                cam_yaw = t * 0.55
                cam_pitch = 0.36 + 0.16 * math.sin(t * 0.35)
                cam_roll = 0.0
                target_y = -0.10

            cam_rot = rot_xyz(cam_pitch, cam_yaw, cam_roll)

            pts, nrms = rose.evaluate(bloom_t, t)
            fall_fade = float(smoothstep(2.6, 5.2, t))
            f_pts, f_nrms = falling.get_geometry(t, fall_fade)

            raw, depth_buf = render_rose_scene(
                rose, pts, nrms, f_pts, f_nrms, cam_rot, cam_dist, target_y, W, H, pal, t
            )
            np.nan_to_num(raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

            smoke = mist.evaluate(phase=t * 0.58, tint=pal["smoke"], halo_boost=approach)
            bg = np.array(pal["bg"], dtype=np.float32)

            if bloom_on:
                r_half = max(2, min(5, H // 28))
                glow = fast_bloom_halfres(raw, r_half=r_half, passes=2)
                frame = bg + smoke * 0.82 + glow * 0.34 + raw * 1.04
            else:
                frame = bg + smoke * 0.78 + raw * 1.06

            embers.render(frame, depth_buf, cam_rot, cam_dist, target_y, t, pal)

            # ACES Filmic Tone-Mapping
            x = np.clip(frame, 0.0, None)
            tm = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
            frame_u8 = np.clip(tm * 255.0, 0, 255).astype(np.uint8)

            mm, ss = divmod(int(t), 60)
            icon = "❚❚" if paused else "▶"
            status = (
                f" {icon} {mm:02d}:{ss:02d}  ✿ {pal['name']}  |  {W}x{H}px  {fps_smooth:4.1f} FPS  |  "
                f"[R]Replay [V]{cam_names[cam_mode]} [C]Color [B]Glow [Space]Pause [Q]Quit"
            )
            sys.stdout.write(encoder.encode(frame_u8, status))
            sys.stdout.flush()

            elapsed = time.perf_counter() - now
            if elapsed < 0.016:
                time.sleep(0.016 - elapsed)

    except KeyboardInterrupt:
        pass
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_term)
        sys.stdout.write("\033[0m\033[?25h\033[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
