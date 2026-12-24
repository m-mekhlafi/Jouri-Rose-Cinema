"""
Royal Jouri Rose — Full HD GPU Cinema Engine (OpenGL 3.3 Core + GLSL)
=====================================================================
A real-time procedural 3D botanical cinema engine designed for discrete NVIDIA GPUs.
Features:
  - 54-petal golden-angle spiral Damask/Jouri rose with GPU vertex morphing (bud -> bloom)
  - Velvet PBR/Charlie Fresnel shading, subsurface scattering, micro-veins & crevice AO
  - 24 refractive crystal 3D dewdrops anchored to moving petals
  - 5 peeling calyx sepals, curved woody stem, 10 hooked thorns & 9 serrated leaflets
  - 20 tumbling 3D falling petals & 200 volumetric bokeh embers
  - Real-time GLSL procedural volumetric mist + dual-pass 16-bit HDR optical bloom
  - ACES Filmic tone mapping, chromatic aberration, film grain & live Diamond-Art mode
"""

import os
# Force PyOpenGL to use GLX under X11/XWayland PRIME offload to prevent context mismatch
os.environ.setdefault("PYOPENGL_PLATFORM", "glx")

import ctypes
import math
import sys
import time
import numpy as np
from cinema_audio import CinemaAudio
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE, FULLSCREEN
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader

TAU = 2.0 * math.pi
GOLDEN_ANGLE = 2.399963229728653


# ============================================================
# Studio Velvet Rose Palettes (Tuned for Linear -> sRGB Gamma)
# ============================================================
PALETTES = [
    {
        "name": "ROYAL JOURI",
        "core":    (0.028, 0.0005, 0.0008),  # Deep pitch-oxblood velvet crevices
        "mid":     (0.580, 0.0040, 0.0055),  # Pure blood-crimson Jouri body
        "velvet":  (1.220, 0.0220, 0.0180),  # Retro-reflective scarlet sheen
        "edge":    (1.680, 0.1100, 0.0450),  # Crisp warm-scarlet rolled lip
        "subsurf": (0.980, 0.0180, 0.0100),  # Translucent backlit ruby glow
        "smoke":   (0.320, 0.0120, 0.0160),  # Dark crimson atmospheric mist
        "bg":      (0.010, 0.0015, 0.0025),
        "ember":   (1.550, 0.4400, 0.1600),
    },
    {
        "name": "BLACK BACCARA",
        "core":    (0.010, 0.0002, 0.0010),
        "mid":     (0.280, 0.0020, 0.0060),
        "velvet":  (0.960, 0.0180, 0.0360),
        "edge":    (1.500, 0.0850, 0.1050),
        "subsurf": (0.680, 0.0100, 0.0200),
        "smoke":   (0.200, 0.0090, 0.0220),
        "bg":      (0.006, 0.0010, 0.0030),
        "ember":   (1.420, 0.2200, 0.2800),
    },
    {
        "name": "MOLTEN GOLD",
        "core":    (0.075, 0.0160, 0.0010),
        "mid":     (0.840, 0.3200, 0.0220),
        "velvet":  (1.420, 0.8200, 0.1600),
        "edge":    (1.850, 1.3600, 0.5200),
        "subsurf": (1.080, 0.4400, 0.0420),
        "smoke":   (0.360, 0.1650, 0.0320),
        "bg":      (0.012, 0.0060, 0.0020),
        "ember":   (1.650, 1.0800, 0.3400),
    },
    {
        "name": "MIDNIGHT SAPPHIRE",
        "core":    (0.005, 0.0120, 0.0750),
        "mid":     (0.025, 0.2000, 0.7800),
        "velvet":  (0.220, 0.7200, 1.4800),
        "edge":    (0.620, 1.2800, 1.8500),
        "subsurf": (0.080, 0.4400, 1.1500),
        "smoke":   (0.045, 0.1550, 0.3600),
        "bg":      (0.003, 0.0060, 0.0150),
        "ember":   (0.500, 1.1800, 1.6500),
    },
    {
        "name": "CRIMSON NEON",
        "core":    (0.045, 0.0030, 0.0320),
        "mid":     (0.700, 0.0240, 0.2200),
        "velvet":  (1.360, 0.1450, 0.5400),
        "edge":    (1.750, 0.4400, 0.7800),
        "subsurf": (1.020, 0.0800, 0.3800),
        "smoke":   (0.380, 0.0600, 0.2400),
        "bg":      (0.012, 0.0030, 0.0140),
        "ember":   (1.550, 0.4800, 0.8800),
    },
]


# ============================================================
# GLSL 330 Core Shaders
# ============================================================
FS_QUAD_VERT = """
#version 330 core
out vec2 v_uv;
void main() {
    // Fullscreen oversized triangle — avoids quad diagonal artifacts
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

SMOKE_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 FragColor;

uniform float u_time;
uniform float u_aspect;
uniform float u_halo;
uniform vec3 u_smoke_tint;
uniform vec3 u_bg_col;

const float TAU = 6.2831853;

float trig_fbm(vec2 p, float seed) {
    float val = 0.0;
    float amp = 0.50;
    float freq = 1.32;
    for (int i = 0; i < 4; i++) {
        float ang = 0.78 * float(i) + seed;
        float ca = cos(ang), sa = sin(ang);
        vec2 rp = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        val += amp * sin(freq * rp.x + 0.68 * cos(freq * rp.y + float(i) * 1.9 + seed));
        freq *= 1.84;
        amp *= 0.52;
    }
    return 0.5 + 0.5 * tanh(val);
}

void main() {
    vec2 uv = (v_uv * 2.0 - 1.0);
    vec2 p = vec2(uv.x * u_aspect, uv.y);

    float phase = u_time * 0.46;
    float q1 = trig_fbm(p * 0.85, 1.3);
    float q2 = trig_fbm(p * 0.85 + vec2(2.3, -1.6), 3.8);
    float n0 = trig_fbm(p * 1.15 + 0.78 * vec2(q1, q2), 0.6);
    float n1 = trig_fbm(p * 1.55 + 0.65 * vec2(-q2, q1), 2.2);

    float c = cos(phase), s = sin(phase);
    float a = TAU * 1.70 * n0 + 1.25 * (q1 * c + q2 * s) - phase;
    float b = TAU * 2.30 * n1 + 0.85 * (q2 * c - q1 * s) - 1.85 * phase;

    float ga = smoothstep(0.24, 0.95, 0.5 + 0.5 * cos(TAU * 1.35 * q1 + phase));
    float gb = smoothstep(0.24, 0.95, 0.5 + 0.5 * cos(TAU * 1.65 * n1 - phase));

    float wave = 0.5 + 0.5 * cos(a);
    float veil = (0.5 + 0.5 * ga) * smoothstep(0.50, 0.95, wave);
    float edge = (0.3 + 0.7 * ga) * exp(-pow((wave - 0.55) / 0.085, 2.0));
    float wisp = (0.2 + 0.8 * veil) * gb * pow(clamp(0.5 + 0.5 * cos(b), 0.0, 1.0), 3.2);

    float dist = length(vec2(uv.x, uv.y * 0.92));
    float vig = 0.20 + 0.80 * (1.0 - smoothstep(0.28, 1.48, dist));
    float halo = exp(-dot(p * vec2(0.72, 0.85), p * vec2(0.72, 0.85)) * 1.50);

    float strength = (0.26 * veil + 0.34 * edge + 0.42 * wisp + 0.05 * n0) * vig;
    strength += halo * (0.18 + 0.16 * u_halo);

    vec3 col = u_bg_col + u_smoke_tint * strength * 0.82;
    FragColor = vec4(col, 1.0);
}
"""

ROSE_VERT = """
#version 330 core
layout(location = 0) in vec3 a_pos0;
layout(location = 1) in vec3 a_pos1;
layout(location = 2) in vec3 a_nrm0;
layout(location = 3) in vec3 a_nrm1;
layout(location = 4) in vec2 a_uv;
layout(location = 5) in vec4 a_meta; // x=ao, y=layer_p, z=delay, w=mat_id

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_bloom;
uniform float u_time;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_meta;

void main() {
    float w = smoothstep(0.0, 1.0, (u_bloom - a_meta.z) / 0.62);
    vec3 pos = mix(a_pos0, a_pos1, w);
    vec3 nrm = normalize(mix(a_nrm0, a_nrm1, w) + vec3(1e-6));

    // Gentle living breeze sway anchored at stem base
    float sway_h = clamp((pos.y + 1.65) / 2.30, 0.0, 1.0);
    float sw = sway_h * sway_h;
    pos.x += 0.030 * sin(u_time * 1.05) * sw;
    pos.z += 0.022 * cos(u_time * 0.86 + 0.65) * sw;

    // Subtle breathing micro-flutter along outer petal lips
    if (a_meta.w < 0.5) {
        float rim_f = smoothstep(0.45, 1.0, a_uv.x) * w;
        pos += nrm * (0.005 * sin(u_time * 1.85 + a_meta.y * 12.0 + a_uv.y * 3.0) * rim_f);
    }

    v_world_pos = pos;
    v_normal = nrm;
    v_uv = a_uv;
    v_meta = a_meta;
    gl_Position = u_proj * u_view * vec4(pos, 1.0);
}
"""

ROSE_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_meta;

out vec4 FragColor;

uniform vec3 u_cam_pos;
uniform float u_time;
uniform vec3 u_core;
uniform vec3 u_mid;
uniform vec3 u_velvet;
uniform vec3 u_edge;
uniform vec3 u_subsurf;

float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

void main() {
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 N = normalize(v_normal);
    // Two-sided rendering for paper-thin curved rose petals
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    // Dynamic 3-Point Cinema Studio Lighting
    float la = 0.36 * sin(u_time * 0.40);
    vec3 L_key = normalize(vec3(-0.54 * cos(la) - 0.14, 0.74, 0.62 + 0.22 * sin(la)));
    vec3 L_rim = normalize(vec3(0.58, 0.36, -0.78));
    vec3 L_fill = normalize(vec3(0.45, -0.25, 0.85));

    vec3 H_key = normalize(L_key + V);
    vec3 H_rim = normalize(L_rim + V);

    float ndotl = max(dot(N, L_key), 0.0);
    float ndotl_wrap = max((dot(N, L_key) + 0.28) / 1.28, 0.0);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float ndoth = max(dot(N, H_key), 0.0);
    float ndoth_r = max(dot(N, H_rim), 0.0);

    float ao = v_meta.x;
    float p = v_meta.y;
    float mat_id = v_meta.w;
    float s = v_uv.x;
    float u = v_uv.y;

    vec3 color = vec3(0.0);

    if (mat_id < 0.5) {
        // ===== MATERIAL 0: PHOTOREAL VELVET JOURI PETAL =====
        float fine_veins = sin(u * 44.0 + p * 19.0 + sin(s * 9.0) * 1.4) * 0.5 + 0.5;
        float micro_grain = hash21(floor(vec2(u * 280.0 + p * 71.0, s * 280.0))) * 0.04;
        float vein_mod = (fine_veins - 0.5) * 0.08 * (1.0 - 0.35 * s);

        // Rich crevice contrast separates every one of the 54 spiral layers
        float grad = clamp(pow(ao, 1.08) + vein_mod, 0.0, 1.0);
        vec3 base_col = mix(u_core, u_mid, grad);

        // Retro-reflective Charlie/Velvet Fresnel sheen along curved folds
        float inv_v = 1.0 - ndotv;
        float velvet_fresnel = pow(inv_v, 2.35) * (0.38 + 0.72 * smoothstep(0.32, 1.0, s));
        float lip_catch = smoothstep(0.85, 1.0, s) * (0.55 + 0.45 * abs(u)) * (0.30 + 0.70 * p);

        // Warm translucent Subsurface Scattering when backlit
        float back_scatter = pow(clamp(dot(V, -L_rim), 0.0, 1.0), 2.5) * 0.45 + max(dot(-N, L_rim), 0.0) * 0.55;
        float sss_thin = smoothstep(0.32, 1.0, s) * (0.35 + 0.65 * abs(u));

        // Delicate satin sheen on rolled lip
        float spec = pow(ndoth, 34.0) * 0.16 * smoothstep(0.50, 1.0, s) * ao;

        float shadow_ao = 0.09 + 0.91 * ao;
        color = base_col * (0.12 + 1.04 * ndotl_wrap) * shadow_ao;
        color += base_col * max(dot(N, L_fill), 0.0) * 0.12 * shadow_ao;
        color += u_velvet * velvet_fresnel * (0.24 + 0.76 * ao) * (0.94 + micro_grain * 4.0);
        color += u_edge * lip_catch * (0.18 + 0.82 * ndotl_wrap) * 0.52;
        color += u_subsurf * back_scatter * sss_thin * 0.48;
        color += vec3(1.0, 0.52, 0.46) * spec;

    } else if (mat_id < 1.5) {
        // ===== MATERIAL 1: WAXY ROSE FOLIAGE (STEM, SEPALS, SERRATED LEAVES) =====
        float mid_vein = exp(-pow(u / 0.14, 2.0));
        float side_veins = pow(max(0.0, sin(s * 34.0 - abs(u) * 14.0)), 6.0) * 0.14;
        float leaf_edge = smoothstep(0.76, 1.0, abs(u)) * p;

        vec3 leaf_col = vec3(0.055, 0.250, 0.078);
        leaf_col += vec3(0.050, 0.150, 0.040) * (mid_vein * 0.65 + side_veins);
        leaf_col = mix(leaf_col, vec3(0.32, 0.040, 0.045), leaf_edge * 0.48);

        float fres = pow(1.0 - ndotv, 2.6);
        float waxy_spec = pow(ndoth, 46.0) * 0.44 + pow(ndoth_r, 32.0) * 0.26;
        float sss_leaf = max(dot(-N, L_rim), 0.0) * 0.26;

        color = leaf_col * (0.18 + 0.94 * ndotl_wrap) * (0.40 + 0.60 * ao);
        color += vec3(0.16, 0.45, 0.12) * sss_leaf;
        color += vec3(0.65, 0.86, 0.68) * waxy_spec;
        color += vec3(0.10, 0.34, 0.14) * fres * 0.36;

    } else if (mat_id < 2.5) {
        // ===== MATERIAL 2: WOODY RED-TIPPED ROSE THORNS =====
        vec3 base_th = vec3(0.18, 0.28, 0.09);
        vec3 tip_th = vec3(0.56, 0.06, 0.05);
        vec3 th_col = mix(base_th, tip_th, smoothstep(0.15, 0.90, p));
        float spec = pow(ndoth, 36.0) * 0.42;
        color = th_col * (0.20 + 0.92 * ndotl_wrap) + vec3(0.85, 0.50, 0.45) * spec;

    } else {
        // ===== MATERIAL 3: CRYSTAL REFRACTIVE WATER DEWDROPS =====
        float fres = pow(1.0 - ndotv, 3.0);
        float glint1 = pow(ndoth, 150.0) * 4.20;
        float glint2 = pow(ndoth_r, 90.0) * 2.10;
        float caustic = pow(max(dot(-N, L_key), 0.0), 3.0) * 0.85;
        vec3 drop_body = mix(u_core * 1.4, u_mid * 0.9, caustic);
        color = drop_body * (0.35 + 0.65 * ndotl)
              + vec3(0.82, 0.92, 1.0) * (fres * 1.15)
              + vec3(1.0, 0.97, 0.95) * (glint1 + glint2);
    }

    FragColor = vec4(color, 1.0);
}
"""

FALLING_VERT = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in vec3 a_seed;   // x0, y0, z0
layout(location = 3) in vec3 a_params; // vy, phase, spin

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_fade;

out vec3 v_world_pos;
out vec3 v_normal;
out float v_fade;

mat3 rot_euler(float rx, float ry, float rz) {
    float cx = cos(rx), sx = sin(rx);
    float cy = cos(ry), sy = sin(ry);
    float cz = cos(rz), sz = sin(rz);
    mat3 mx = mat3(1,0,0, 0,cx,sx, 0,-sx,cx);
    mat3 my = mat3(cy,0,-sy, 0,1,0, sy,0,cy);
    mat3 mz = mat3(cz,sz,0, -sz,cz,0, 0,0,1);
    return mz * my * mx;
}

void main() {
    float vy = a_params.x;
    float ph = a_params.y;
    float sp = a_params.z;

    float y = 1.95 - mod(a_seed.y + vy * u_time + 1.95, 3.90);
    float x = a_seed.x + 0.34 * sin(u_time * 0.68 + ph);
    float z = a_seed.z + 0.34 * cos(u_time * 0.56 + ph * 1.37);

    mat3 R = rot_euler(u_time * sp * 0.9 + ph, u_time * sp * 1.15, u_time * sp * 0.65);
    vec3 wpos = R * (a_pos * max(u_fade, 0.001)) + vec3(x, y, z);
    vec3 wnrm = normalize(R * a_nrm);

    float edge_fade = smoothstep(-1.95, -1.30, y) * (1.0 - smoothstep(1.30, 1.95, y));
    v_world_pos = wpos;
    v_normal = wnrm;
    v_fade = u_fade * edge_fade;
    gl_Position = u_proj * u_view * vec4(wpos, 1.0);
}
"""

FALLING_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in float v_fade;

out vec4 FragColor;

uniform vec3 u_cam_pos;
uniform vec3 u_core;
uniform vec3 u_mid;
uniform vec3 u_velvet;

void main() {
    if (v_fade < 0.02) discard;
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 N = normalize(v_normal);
    if (dot(N, V) < 0.0) N = -N;

    vec3 L = normalize(vec3(-0.48, 0.72, 0.65));
    float ndotl = max((dot(N, L) + 0.30) / 1.30, 0.0);
    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.2);

    vec3 col = mix(u_core, u_mid, 0.76) * (0.20 + 0.94 * ndotl) + u_velvet * fres * 0.55;
    FragColor = vec4(col * v_fade, 1.0);
}
"""

EMBER_VERT = """
#version 330 core
layout(location = 0) in vec4 a_orbit; // angle0, radius, y0, vy
layout(location = 1) in vec4 a_props; // v_ang, phase, size, warmth

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_res_y;

out float v_alpha;
out float v_warmth;

void main() {
    float ang = a_orbit.x + a_props.x * u_time;
    float r = a_orbit.y + 0.14 * sin(u_time * 0.65 + a_props.y);
    float y = mod(a_orbit.z + a_orbit.w * u_time + 2.0, 4.0) - 2.0;

    vec3 wpos = vec3(r * cos(ang), y, r * sin(ang));
    vec4 vpos = u_view * vec4(wpos, 1.0);
    gl_Position = u_proj * vpos;

    float depth = max(-vpos.z, 0.35);
    float twinkle = 0.35 + 0.65 * sin(u_time * 2.6 + a_props.y);
    float y_fade = smoothstep(-2.0, -1.25, y) * (1.0 - smoothstep(1.25, 2.0, y));

    gl_PointSize = clamp((a_props.z * u_res_y * 0.020) / depth, 2.0, 32.0);
    v_alpha = twinkle * y_fade * clamp(2.4 / depth, 0.30, 1.15);
    v_warmth = a_props.w;
}
"""

EMBER_FRAG = """
#version 330 core
in float v_alpha;
in float v_warmth;
out vec4 FragColor;

uniform vec3 u_ember_col;

void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;
    float bokeh = exp(-r2 * 18.0);
    float core = exp(-r2 * 85.0);
    vec3 col = mix(u_ember_col, vec3(1.0, 0.94, 0.84), core * 0.65 + v_warmth * 0.25);
    float a = (bokeh * 0.72 + core * 0.90) * v_alpha;
    FragColor = vec4(col * a, a);
}
"""

BRIGHT_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 FragColor;
uniform sampler2D u_scene;

void main() {
    vec3 col = texture(u_scene, v_uv).rgb;
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(0.58, 1.38, lum);
    FragColor = vec4(col * soft, 1.0);
}
"""

BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 FragColor;
uniform sampler2D u_tex;
uniform vec2 u_dir;

void main() {
    const float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        vec2 off = u_dir * float(i) * 1.35;
        res += texture(u_tex, v_uv + off).rgb * w[i];
        res += texture(u_tex, v_uv - off).rgb * w[i];
    }
    FragColor = vec4(res, 1.0);
}
"""

COMPOSITE_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 FragColor;

uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform vec2 u_res;
uniform float u_bloom_strength;
uniform float u_diamond_mode;
uniform float u_time;

float rand_grain(vec2 co) {
    return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    vec2 uv = v_uv;
    vec2 centered = uv - 0.5;
    float r_dist = length(centered);

    // Subtle cinema lens chromatic aberration near edges
    vec2 ca = centered * (0.0018 * r_dist);
    vec3 hdr;
    hdr.r = texture(u_scene, uv + ca).r;
    hdr.g = texture(u_scene, uv).g;
    hdr.b = texture(u_scene, uv - ca).b;

    vec3 bloom = texture(u_bloom, uv).rgb;
    vec3 col = hdr + bloom * u_bloom_strength;

    // Optional Diamond-Art Crystalline Mosaic Mode ([D] key)
    if (u_diamond_mode > 0.5) {
        float cell = 5.0;
        vec2 px = uv * u_res;
        vec2 cid = floor(px / cell);
        vec2 sample_uv = (cid + 0.5) * cell / u_res;
        vec3 c_cell = texture(u_scene, sample_uv).rgb + texture(u_bloom, sample_uv).rgb * u_bloom_strength;

        vec2 f = fract(px / cell) * 2.0 - 1.0;
        float d1 = abs(f.x) + abs(f.y);
        float facet = clamp(1.30 - 0.62 * d1, 0.18, 1.24);
        float glint = 0.22 * exp(-dot(f + vec2(0.35), f + vec2(0.35)) / 0.18);
        float scan = 0.90 + 0.10 * sin(px.y * 1.2566);
        col = c_cell * (facet + glint) * scan + bloom * (u_bloom_strength * 0.45);
    }

    // ACES Filmic Tone Mapping
    col = max(col, vec3(0.0));
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);

    // Cinema Vignette & subtle micro-grain (prevents dark banding)
    float vig = 1.0 - smoothstep(0.55, 1.22, r_dist * 1.35) * 0.34;
    col *= vig;
    col += (rand_grain(uv * u_res + fract(u_time)) - 0.5) * 0.010;

    // sRGB Gamma
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    FragColor = vec4(col, 1.0);
}
"""


# ============================================================
# Math, Matrix & OpenGL Utilities
# ============================================================
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_in_out_cubic(t):
    t = max(0.0, min(1.0, float(t)))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) * 0.5


def rot_xyz(pitch, yaw, roll):
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


def compute_normals(grid):
    """Computes smooth analytical surface normals for a parametric (S, U, 3) grid."""
    ds = np.gradient(grid, axis=0)
    du = np.gradient(grid, axis=1)
    n = np.cross(ds, du)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)


def grid_indices(ns, nu, offset):
    """Generates indexed triangle list for an (ns x nu) parametric mesh grid."""
    i = np.arange(ns - 1, dtype=np.uint32)[:, None]
    j = np.arange(nu - 1, dtype=np.uint32)[None, :]
    v00 = offset + i * nu + j
    v01 = v00 + 1
    v10 = v00 + nu
    v11 = v10 + 1
    t1 = np.stack([v00, v10, v11], axis=-1)
    t2 = np.stack([v00, v11, v01], axis=-1)
    return np.concatenate([t1.reshape(-1), t2.reshape(-1)])


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    eye = np.array(eye, dtype=np.float32)
    target = np.array(target, dtype=np.float32)
    up = np.array(up, dtype=np.float32)
    f = target - eye
    f /= (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up)
    s /= (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


class Shader:
    """Thin wrapper around GLSL shader programs with cached uniform locations."""
    def __init__(self, vsrc, fsrc):
        self.prog = compileProgram(
            compileShader(vsrc, GL_VERTEX_SHADER),
            compileShader(fsrc, GL_FRAGMENT_SHADER),
            validate=False,
        )
        self._locs = {}

    def use(self):
        glUseProgram(self.prog)

    def loc(self, name):
        l = self._locs.get(name)
        if l is None:
            l = glGetUniformLocation(self.prog, name)
            self._locs[name] = l
        return l

    def set1i(self, name, v):
        l = self.loc(name)
        if l != -1:
            glUniform1i(l, int(v))

    def set1f(self, name, v):
        l = self.loc(name)
        if l != -1:
            glUniform1f(l, float(v))

    def set2f(self, name, x, y):
        l = self.loc(name)
        if l != -1:
            glUniform2f(l, float(x), float(y))

    def set3f(self, name, rgb):
        l = self.loc(name)
        if l != -1:
            glUniform3f(l, float(rgb[0]), float(rgb[1]), float(rgb[2]))

    def setmat4(self, name, mat):
        l = self.loc(name)
        if l != -1:
            glUniformMatrix4fv(l, 1, GL_TRUE, np.ascontiguousarray(mat, dtype=np.float32))


class Framebuffer:
    """16-bit floating-point HDR offscreen framebuffer with optional depth attachment."""
    def __init__(self, width, height, with_depth=False):
        self.w = max(1, int(width))
        self.h = max(1, int(height))
        self.fbo = int(glGenFramebuffers(1))
        self.tex = int(glGenTextures(1))
        self.rbo = 0

        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, self.w, self.h, 0, GL_RGBA, GL_FLOAT, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.tex, 0)

        if with_depth:
            self.rbo = int(glGenRenderbuffers(1))
            glBindRenderbuffer(GL_RENDERBUFFER, self.rbo)
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, self.w, self.h)
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.rbo)

        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OpenGL Framebuffer is incomplete!")
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def destroy(self):
        glDeleteTextures([self.tex])
        if self.rbo:
            glDeleteRenderbuffers(1, [self.rbo])
        glDeleteFramebuffers(1, [self.fbo])


# ============================================================
# 1. Procedural 3D Botanical Royal Jouri Rose Mesh (~75k Tris)
# ============================================================
def build_rose_mesh(n_petals=54, seed=42):
    rng = np.random.default_rng(seed)
    verts_list = []
    idx_list = []
    v_offset = 0

    def add_grid(g0, g1, n0, n1, s_arr, u_arr, ao_arr, layer_arr, delay_val, mat_id):
        nonlocal v_offset
        ns, nu = g0.shape[0], g0.shape[1]
        cnt = ns * nu
        s_b = np.broadcast_to(s_arr, (ns, nu)).reshape(cnt, 1)
        u_b = np.broadcast_to(u_arr, (ns, nu)).reshape(cnt, 1)
        ao_b = np.broadcast_to(ao_arr, (ns, nu)).reshape(cnt, 1)
        ly_b = np.broadcast_to(layer_arr, (ns, nu)).reshape(cnt, 1)
        dl_b = np.full((cnt, 1), delay_val, dtype=np.float32)
        mt_b = np.full((cnt, 1), mat_id, dtype=np.float32)

        block = np.hstack([
            g0.reshape(cnt, 3),
            g1.reshape(cnt, 3),
            n0.reshape(cnt, 3),
            n1.reshape(cnt, 3),
            s_b, u_b, ao_b, ly_b, dl_b, mt_b,
        ]).astype(np.float32)
        verts_list.append(block)
        idx_list.append(grid_indices(ns, nu, v_offset))
        v_offset += cnt

    # --- A. 54 Broad, Lush Rounded-Lip Jouri Rose Petals ---
    ns, nu = 28, 20
    s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[:, None]
    u = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[None, :]
    s_safe = np.maximum(s, 0.0)

    # Full rounded heart/velvet silhouette characteristic of Damask/Jouri roses
    w_s = (0.22 + 0.78 * np.sin(0.5 * math.pi * (s_safe ** 0.58))) * (1.0 - 0.12 * (s_safe ** 4.5))
    arch_top = 1.0 - 0.14 * (u ** 2) * (0.25 + 0.75 * s)
    lip = smoothstep(0.54, 1.0, s)
    lip_sq = lip * lip

    dew_anchors = []

    for i in range(n_petals):
        p = i / float(n_petals - 1)  # 0 = tight spiral heart, 1 = broad outer guard petals
        theta = i * GOLDEN_ANGLE + rng.uniform(-0.032, 0.032)
        ph = rng.uniform(0.0, TAU)
        size_j = rng.uniform(0.96, 1.04)

        half_ang = (0.94 - 0.24 * p) * w_s
        phi = theta + u * half_ang + 0.22 * (1.0 - p) * s
        ruffle = 0.011 * (0.25 + 0.75 * p) * lip * np.sin(4.2 * u + ph)

        # Closed Rosebud state
        r_c = (0.018 + 0.152 * (p ** 1.15)) + (0.032 + 0.118 * p) * np.sin(math.pi * (0.10 + 0.84 * s))
        y_c = 0.052 * (1.0 - p) + (0.37 + 0.16 * p) * size_j * s * arch_top
        g0 = np.stack([r_c * np.cos(phi), y_c, r_c * np.sin(phi)], axis=-1)

        # Lush Open Jouri Rose state: deep cupped body + smooth rolled-back velvety lip
        base_r = 0.020 + 0.135 * (p ** 1.12)
        cup_belly = (0.035 + 0.145 * p) * np.sin(math.pi * (0.12 + 0.76 * s_safe))
        flare_r = (0.038 + 0.440 * (p ** 1.28)) * (s_safe ** 0.92)
        curl_r = (0.015 + 0.215 * (p ** 1.08)) * (lip ** 1.80) * (0.72 + 0.36 * (u ** 2))
        soft_tip = 0.028 * (0.25 + 0.75 * p) * lip_sq * np.exp(-((u / 0.45) ** 2))
        r_o = (base_r + cup_belly + flare_r + curl_r + soft_tip + ruffle) * size_j

        h_o = (0.43 + 0.23 * (p ** 0.70)) * size_j
        droop = (0.02 + 0.28 * (p ** 1.55)) * (s_safe ** 1.65) + (0.02 + 0.16 * p) * (lip ** 2.3) * (0.55 + 0.45 * (u ** 2))
        y_o = 0.060 * (1.0 - p) + h_o * s * arch_top - droop + ruffle * 0.40
        g1 = np.stack([r_o * np.cos(phi), y_o, r_o * np.sin(phi)], axis=-1)

        n0, n1 = compute_normals(g0), compute_normals(g1)
        out_dir = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], axis=-1)
        if np.mean(np.sum(n1 * out_dir, axis=-1)) < 0.0:
            n0, n1 = -n0, -n1

        # Anchor 24 crystal dewdrops onto outer/mid petals
        if i >= int(n_petals * 0.36) and (i % 2 == 0) and len(dew_anchors) < 24:
            si = int(rng.integers(14, 24))
            ui = int(rng.integers(4, 16))
            dew_anchors.append((g0[si, ui], n0[si, ui], g1[si, ui], n1[si, ui], 0.72 * ((1.0 - p) ** 1.15)))

        ao = (0.04 + 0.96 * np.power(s_safe, 1.38)) * (0.16 + 0.84 * (p ** 0.68))
        delay = 0.72 * ((1.0 - p) ** 1.15)
        add_grid(g0, g1, n0, n1, s, u, ao, np.float32(p), delay, 0.0)

    # --- B. 24 Crystal 3D Water Dewdrops ---
    du_g = np.linspace(0.0, math.pi, 10, dtype=np.float32)[:, None]
    dv_g = np.linspace(0.0, TAU, 14, dtype=np.float32)[None, :]
    sx = np.sin(du_g) * np.cos(dv_g)
    sy = np.broadcast_to(np.cos(du_g), sx.shape)
    sz = np.sin(du_g) * np.sin(dv_g)
    sph = np.stack([sx, sy, sz], axis=-1)

    for pos0, nm0, pos1, nm1, dly in dew_anchors:
        rad = rng.uniform(0.011, 0.022)
        d0 = pos0 + nm0 * (rad * 0.45) + sph * rad
        d1 = pos1 + nm1 * (rad * 0.45) + sph * rad
        add_grid(d0, d1, sph, sph, np.float32(0.5), np.float32(0.0), np.float32(1.0), np.float32(1.0), dly, 3.0)

    # --- C. Swollen Green Receptacle ---
    rs = np.linspace(0.0, 1.0, 14, dtype=np.float32)[:, None]
    rp = np.linspace(0.0, TAU, 20, dtype=np.float32)[None, :]
    r_rec = 0.036 + 0.090 * np.power(np.maximum(0.0, np.sin(math.pi * (rs ** 0.75))), 0.8)
    y_rec = np.broadcast_to(-0.18 + 0.22 * rs, (14, 20))
    g_rec = np.stack([r_rec * np.cos(rp), y_rec, r_rec * np.sin(rp)], axis=-1)
    n_rec = compute_normals(g_rec)
    if np.mean(np.sum(n_rec * np.stack([np.cos(rp), np.zeros_like(rp), np.sin(rp)], axis=-1), axis=-1)) < 0.0:
        n_rec = -n_rec
    add_grid(g_rec, g_rec, n_rec, n_rec, rs, np.float32(0.0), np.float32(0.75), np.float32(0.0), 0.0, 1.0)

    # --- D. 5 Peeling Calyx Sepals ---
    ss = np.linspace(0.0, 1.0, 20, dtype=np.float32)[:, None]
    su = np.linspace(-1.0, 1.0, 10, dtype=np.float32)[None, :]
    sep_w = 0.090 * np.power(np.maximum(0.0, np.sin(math.pi * (0.14 + 0.86 * ss))), 0.7) * (1.0 - 0.58 * ss)
    for k in range(5):
        ang = TAU * k / 5.0 + 0.25
        r_sc = 0.115 + 0.148 * np.sin(math.pi * (0.12 + 0.78 * ss))
        y_sc = np.broadcast_to(-0.02 + 0.44 * ss, (20, 10))
        r_so = 0.115 + 0.39 * ss + 0.15 * (ss ** 2)
        y_so = np.broadcast_to(-0.02 + 0.07 * ss - 0.38 * (ss ** 1.9), (20, 10))

        ct, st = math.cos(ang), math.sin(ang)
        tx, tz = -st, ct
        g_sc = np.stack([r_sc * ct + su * sep_w * tx, y_sc, r_sc * st + su * sep_w * tz], axis=-1)
        g_so = np.stack([r_so * ct + su * sep_w * tx, y_so, r_so * st + su * sep_w * tz], axis=-1)
        add_grid(g_sc, g_so, compute_normals(g_sc), compute_normals(g_so), ss, su, 0.55 + 0.45 * ss, np.float32(0.5), -0.18, 1.0)

    # --- E. S-Curved Woody Stem ---
    st_t = np.linspace(0.0, 1.0, 72, dtype=np.float32)[:, None]
    st_p = np.linspace(0.0, TAU, 16, dtype=np.float32)[None, :]
    stem_y = np.broadcast_to(-0.16 - 1.65 * st_t, (72, 16))
    stem_x = 0.10 * np.sin(3.1 * st_t)
    stem_z = 0.065 * np.cos(2.5 * st_t) - 0.065
    stem_r = 0.036 * (1.0 + 0.26 * st_t)
    g_st = np.stack([stem_x + stem_r * np.cos(st_p), stem_y, stem_z + stem_r * np.sin(st_p)], axis=-1)
    n_st = np.broadcast_to(np.stack([np.cos(st_p), np.zeros_like(st_p), np.sin(st_p)], axis=-1), (72, 16, 3))
    add_grid(g_st, g_st, n_st, n_st, st_t, np.float32(0.0), 0.85 - 0.35 * st_t, np.float32(0.0), 0.0, 1.0)

    # --- F. 10 Sharp Hooked 3D Rose Thorns ---
    ts = np.linspace(0.0, 1.0, 12, dtype=np.float32)[:, None]
    tp = np.linspace(0.0, TAU, 10, dtype=np.float32)[None, :]
    tr = 0.023 * np.power(np.maximum(0.0, 1.0 - ts), 1.35)
    for k, frac in enumerate(np.linspace(0.11, 0.90, 10)):
        ang = k * 2.15 + 0.4
        sy0 = -0.16 - 1.65 * frac
        sx0 = 0.10 * math.sin(3.1 * frac)
        sz0 = 0.065 * math.cos(2.5 * frac) - 0.065
        sr0 = 0.036 * (1.0 + 0.26 * frac)

        ct, st_a = math.cos(ang), math.sin(ang)
        reach = sr0 * 0.84 + 0.092 * ts
        hook_y = -0.052 * (ts ** 1.75)
        g_th = np.stack([
            sx0 + reach * ct + tr * (-st_a * np.cos(tp)),
            sy0 + hook_y + tr * np.sin(tp),
            sz0 + reach * st_a + tr * (ct * np.cos(tp)),
            ], axis=-1)
        add_grid(g_th, g_th, compute_normals(g_th), compute_normals(g_th), ts, np.float32(0.0), 0.65 + 0.35 * ts, ts, 0.0, 2.0)

    # --- G. 3 Compound Serrated Rose Leaves (9 Detailed Leaflets) ---
    ls = np.linspace(0.0, 1.0, 22, dtype=np.float32)[:, None]
    lu = np.linspace(-1.0, 1.0, 14, dtype=np.float32)[None, :]
    sin_ls = np.maximum(0.0, np.sin(math.pi * ls))
    serration = 1.0 + 0.095 * np.sin(28.0 * ls) * sin_ls
    lw_prof = np.power(np.maximum(0.0, np.sin(math.pi * (ls ** 0.72))), 0.75) * serration

    leaf_branches = [
        (0.24, (0.34, 0.24, -0.78)),
        (0.48, (0.30, -0.35, +0.82)),
        (0.72, (0.28, 1.95, -0.76)),
    ]
    for frac, base_rot in leaf_branches:
        by = -0.16 - 1.65 * frac
        bx = 0.10 * math.sin(3.1 * frac)
        bz = 0.065 * math.cos(2.5 * frac) - 0.065
        base_pt = np.array([bx, by, bz], dtype=np.float32)

        sub_specs = [
            ((0.0, 0.0, 0.0), base_rot, 0.52, 0.155),
            ((0.0, -0.02, 0.0), (base_rot[0] + 0.22, base_rot[1] + 0.62, base_rot[2] * 0.75), 0.36, 0.112),
            ((0.0, -0.02, 0.0), (base_rot[0] - 0.18, base_rot[1] - 0.62, base_rot[2] * 0.75), 0.36, 0.112),
        ]
        for off, rot_a, llen, lwid in sub_specs:
            rmat = rot_xyz(*rot_a)
            lx = lu * lwid * lw_prof
            ly = np.broadcast_to(llen * ls, (22, 14))
            lz = -0.16 * llen * (ls ** 2.0) + 0.024 * np.abs(lu) * sin_ls
            gl = np.stack([lx, ly, lz], axis=-1)
            nl = (compute_normals(gl).reshape(-1, 3) @ rmat.T).reshape(22, 14, 3)
            pl = (gl.reshape(-1, 3) @ rmat.T + base_pt + np.array(off, np.float32)).reshape(22, 14, 3)
            pl_c = base_pt + (pl - base_pt) * 0.32
            add_grid(pl_c, pl, nl, nl, ls, lu, 0.52 + 0.48 * (1.0 - ls * 0.32), np.float32(1.0), -0.10, 1.0)

    verts = np.vstack(verts_list).astype(np.float32)
    indices = np.concatenate(idx_list).astype(np.uint32)
    return verts, indices


def build_falling_petals(count=20, seed=99):
    """Builds 20 cupped 3D rose petals that drift and tumble around the main rose."""
    rng = np.random.default_rng(seed)
    ns, nu = 14, 10
    s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[:, None]
    u = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[None, :]
    w = 0.082 * np.power(np.maximum(0.0, np.sin(math.pi * (0.14 + 0.86 * s))), 0.65)
    lx = u * w
    ly = 0.12 * (s - 0.5) * (1.0 - 0.18 * (u ** 2))
    lz = 0.032 * (u ** 2) + 0.024 * ((s - 0.5) ** 2)
    g = np.stack([lx, ly, lz], axis=-1)
    n = compute_normals(g)
    base_p = g.reshape(-1, 3)
    base_n = n.reshape(-1, 3)
    cnt = ns * nu

    verts_list, idx_list = [], []
    for i in range(count):
        seed_pos = np.broadcast_to(
            np.array([rng.uniform(-1.6, 1.6), rng.uniform(-1.9, 1.9), rng.uniform(-1.5, 1.5)], np.float32),
            (cnt, 3),
        )
        params = np.broadcast_to(
            np.array([rng.uniform(0.14, 0.30), rng.uniform(0.0, TAU), rng.uniform(0.55, 1.65)], np.float32),
            (cnt, 3),
        )
        verts_list.append(np.hstack([base_p, base_n, seed_pos, params]).astype(np.float32))
        idx_list.append(grid_indices(ns, nu, i * cnt))

    return np.vstack(verts_list).astype(np.float32), np.concatenate(idx_list).astype(np.uint32)


def build_embers(count=200, seed=55):
    """Generates orbital parameters for 200 glowing volumetric bokeh particles."""
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(0.0, TAU, count),     # angle0
        rng.uniform(0.32, 2.75, count),   # radius
        rng.uniform(-2.0, 2.0, count),    # y0
        rng.uniform(0.08, 0.28, count),   # vy
        rng.uniform(-0.30, 0.30, count),  # v_ang
        rng.uniform(0.0, TAU, count),     # phase
        rng.uniform(0.65, 1.85, count),   # size
        rng.uniform(0.0, 1.0, count),     # warmth
    ]).astype(np.float32)


def upload_mesh(verts, indices, attrib_sizes):
    """Uploads interleaved vertex data and optional index buffer to GPU VRAM."""
    vao = int(glGenVertexArrays(1))
    vbo = int(glGenBuffers(1))
    ebo = int(glGenBuffers(1)) if indices is not None else 0
    glBindVertexArray(vao)

    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)

    if indices is not None:
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)

    stride = sum(attrib_sizes) * 4
    offset = 0
    for loc, sz in enumerate(attrib_sizes):
        glEnableVertexAttribArray(loc)
        glVertexAttribPointer(loc, sz, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(offset))
        offset += sz * 4

    glBindVertexArray(0)
    return vao, (len(indices) if indices is not None else len(verts))


# ============================================================
# 2. Main 1080p NVIDIA GPU Cinema Application
# ============================================================
def main():
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)

    # Start straight in native Full HD fullscreen (press [F] anytime to switch to windowed)
    win_flags = DOUBLEBUF | OPENGL | RESIZABLE
    fs_flags = DOUBLEBUF | OPENGL | FULLSCREEN
    is_fullscreen = True
    pygame.display.set_mode((0, 0), fs_flags)
    win_w, win_h = pygame.display.get_surface().get_size()
    pygame.display.set_caption("ROYAL JOURI ROSE — GPU Cinema Engine")

    renderer = (glGetString(GL_RENDERER) or b"Unknown").decode("utf-8", errors="ignore")
    vendor = (glGetString(GL_VENDOR) or b"Unknown").decode("utf-8", errors="ignore")
    gl_ver = (glGetString(GL_VERSION) or b"Unknown").decode("utf-8", errors="ignore")
    print("=" * 64)
    print(f"  ACTIVE GPU : {renderer} ({vendor})")
    print(f"  OPENGL VER : {gl_ver}")
    print(f"  RESOLUTION : {win_w}x{win_h} (Fullscreen)")
    print("=" * 64)

    # Compile all GLSL shader programs with clear error reporting
    try:
        sh_smoke = Shader(FS_QUAD_VERT, SMOKE_FRAG)
        sh_rose = Shader(ROSE_VERT, ROSE_FRAG)
        sh_fall = Shader(FALLING_VERT, FALLING_FRAG)
        sh_ember = Shader(EMBER_VERT, EMBER_FRAG)
        sh_bright = Shader(FS_QUAD_VERT, BRIGHT_FRAG)
        sh_blur = Shader(FS_QUAD_VERT, BLUR_FRAG)
        sh_comp = Shader(FS_QUAD_VERT, COMPOSITE_FRAG)
    except Exception as exc:
        print(f"Shader compilation error: {exc}", file=sys.stderr)
        pygame.quit()
        sys.exit(1)

    # Build & Upload 3D Geometry Once to GPU VRAM
    t0 = time.perf_counter()
    rose_v, rose_i = build_rose_mesh(n_petals=54, seed=42)
    fall_v, fall_i = build_falling_petals(count=20, seed=99)
    ember_v = build_embers(count=200, seed=55)

    rose_vao, rose_count = upload_mesh(rose_v, rose_i, [3, 3, 3, 3, 2, 4])
    fall_vao, fall_count = upload_mesh(fall_v, fall_i, [3, 3, 3, 3])
    ember_vao, ember_count = upload_mesh(ember_v, None, [4, 4])
    empty_vao = int(glGenVertexArrays(1))

    print(f"  MESH READY : {(rose_count + fall_count) // 3:,} smooth 3D triangles in {(time.perf_counter() - t0)*1000:.0f} ms")
    print("  CONTROLS   : [Mouse Drag] Orbit | [Scroll] Zoom | [F] Fullscreen/Window")
    print("               [R] Replay | [V] Camera | [C] Color | [D] Diamond | [B] Bloom | [Space] Pause | [Q/Esc] Quit")

    def make_fbos(w, h):
        return (
            Framebuffer(w, h, with_depth=True),
            Framebuffer(max(1, w // 2), max(1, h // 2), with_depth=False),
            Framebuffer(max(1, w // 2), max(1, h // 2), with_depth=False),
        )

    fbo_scene, fbo_b1, fbo_b2 = make_fbos(win_w, win_h)
    glEnable(GL_PROGRAM_POINT_SIZE)

    # Interactive State
    pal_idx = 0
    cam_mode = 0  # 0=CINEMA, 1=MACRO HEART, 2=360 HERO, 3=FREE MOUSE
    cam_names = ("CINEMA", "MACRO", "360°", "FREE")
    diamond_mode = False
    bloom_on = True
    paused = False

    # Manual Mouse Camera State
    user_yaw = 0.0
    user_pitch = 0.52
    user_dist = 2.25
    dragging = False

    sim_t = 0.0
    prev_wall = time.perf_counter()
    fps_smooth = 60.0
    title_timer = 0.0

    running = True
    try:
        audio = CinemaAudio()
        audio.start(fade_ms=2800)
        while running:
            now = time.perf_counter()
            dt = min(max(now - prev_wall, 1e-4), 0.1)
            prev_wall = now
            fps_smooth = 0.90 * fps_smooth + 0.10 * (1.0 / dt)

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.VIDEORESIZE and not is_fullscreen:
                    pygame.display.set_mode((max(320, ev.w), max(240, ev.h)), win_flags)
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 1:
                        dragging = True
                        cam_mode = 3
                    elif ev.button == 4:
                        user_dist = max(0.85, user_dist * 0.90)
                        cam_mode = 3
                    elif ev.button == 5:
                        user_dist = min(9.50, user_dist * 1.11)
                        cam_mode = 3
                elif ev.type == pygame.MOUSEBUTTONUP:
                    if ev.button == 1:
                        dragging = False
                elif ev.type == pygame.MOUSEMOTION and dragging:
                    dx, dy = ev.rel
                    user_yaw -= dx * 0.0075
                    user_pitch = max(-1.15, min(1.38, user_pitch + dy * 0.0075))
                elif ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        paused = not paused
                        audio.set_paused(paused)
                    elif ev.key == pygame.K_m:
                        audio.toggle_mute()
                    elif ev.key == pygame.K_r:
                        sim_t = 0.0
                        cam_mode = 0
                        paused = False
                    elif ev.key == pygame.K_c:
                        pal_idx = (pal_idx + 1) % len(PALETTES)
                    elif ev.key == pygame.K_v:
                        cam_mode = (cam_mode + 1) % 4
                    elif ev.key == pygame.K_d:
                        diamond_mode = not diamond_mode
                    elif ev.key == pygame.K_b:
                        bloom_on = not bloom_on
                    elif ev.key == pygame.K_f:
                        is_fullscreen = not is_fullscreen
                        if is_fullscreen:
                            pygame.display.set_mode((0, 0), fs_flags)
                        else:
                            pygame.display.set_mode((1280, 720), win_flags)

            # Always keep HDR FBOs & viewport locked to the real display/window pixel size
            cur_w, cur_h = pygame.display.get_surface().get_size()
            if cur_w > 0 and cur_h > 0 and (cur_w != win_w or cur_h != win_h):
                win_w, win_h = cur_w, cur_h
                for f in (fbo_scene, fbo_b1, fbo_b2):
                    f.destroy()
                fbo_scene, fbo_b1, fbo_b2 = make_fbos(win_w, win_h)

            if not paused:
                sim_t += dt

            t = sim_t
            pal = PALETTES[pal_idx]
            aspect = win_w / float(win_h)

            # --- Cinematic Timeline & Camera Choreography ---
            approach = ease_in_out_cubic(t / 5.0)
            bloom_t = float(smoothstep(1.3, 7.2, t)) * 1.52
            fall_fade = float(smoothstep(2.8, 5.6, t))

            if cam_mode == 0:
                # CINEMA: Sweeping crane fly-in from far away -> lush hero orbit
                dist = 9.20 - 7.05 * approach + 0.20 * math.sin(max(0.0, t - 5.0) * 0.40)
                yaw = -1.35 * (1.0 - approach) + max(0.0, t - 3.8) * 0.30
                pitch = -0.08 * (1.0 - approach) + 0.56 * approach + 0.16 * math.sin(max(0.0, t - 5.0) * 0.30)
                target_y = -0.35 * (1.0 - approach) + 0.16 * approach
                user_yaw, user_pitch, user_dist = yaw, pitch, dist
            elif cam_mode == 1:
                # MACRO HEART: Extreme close-up into spiral crimson core & dewdrops
                dist = 1.38 + 0.10 * math.sin(t * 0.50)
                yaw = t * 0.25
                pitch = 0.98 + 0.08 * math.cos(t * 0.38)
                target_y = 0.32
            elif cam_mode == 2:
                # 360° HERO ORBIT: Full silhouette with thorny stem & serrated leaves
                dist = 2.72
                yaw = t * 0.48
                pitch = 0.34 + 0.14 * math.sin(t * 0.32)
                target_y = -0.14
            else:
                # FREE MOUSE ORBIT & ZOOM
                dist = user_dist
                yaw = user_yaw
                pitch = user_pitch
                target_y = 0.14

            eye = (
                dist * math.cos(pitch) * math.sin(yaw),
                target_y + dist * math.sin(pitch),
                dist * math.cos(pitch) * math.cos(yaw),
            )
            view_mat = look_at(eye, (0.0, target_y, 0.0), (0.0, 1.0, 0.0))
            proj_mat = perspective(40.0, aspect, 0.1, 40.0)

            # ====================================================
            # PASS 1: Volumetric Smoke Backdrop -> HDR Scene FBO
            # ====================================================
            glBindFramebuffer(GL_FRAMEBUFFER, fbo_scene.fbo)
            glViewport(0, 0, win_w, win_h)
            glClear(GL_DEPTH_BUFFER_BIT)
            glDisable(GL_DEPTH_TEST)
            glDisable(GL_BLEND)

            sh_smoke.use()
            sh_smoke.set1f("u_time", t)
            sh_smoke.set1f("u_aspect", aspect)
            sh_smoke.set1f("u_halo", approach)
            sh_smoke.set3f("u_smoke_tint", pal["smoke"])
            sh_smoke.set3f("u_bg_col", pal["bg"])
            glBindVertexArray(empty_vao)
            glDrawArrays(GL_TRIANGLES, 0, 3)

            # ====================================================
            # PASS 2: 54-Petal Velvet Rose + Falling Petals -> HDR
            # ====================================================
            glEnable(GL_DEPTH_TEST)
            glDepthMask(GL_TRUE)
            glDisable(GL_CULL_FACE)

            sh_rose.use()
            sh_rose.setmat4("u_view", view_mat)
            sh_rose.setmat4("u_proj", proj_mat)
            sh_rose.set1f("u_bloom", bloom_t)
            sh_rose.set1f("u_time", t)
            sh_rose.set3f("u_cam_pos", eye)
            sh_rose.set3f("u_core", pal["core"])
            sh_rose.set3f("u_mid", pal["mid"])
            sh_rose.set3f("u_velvet", pal["velvet"])
            sh_rose.set3f("u_edge", pal["edge"])
            sh_rose.set3f("u_subsurf", pal["subsurf"])
            glBindVertexArray(rose_vao)
            glDrawElements(GL_TRIANGLES, rose_count, GL_UNSIGNED_INT, None)

            if fall_fade > 0.01:
                sh_fall.use()
                sh_fall.setmat4("u_view", view_mat)
                sh_fall.setmat4("u_proj", proj_mat)
                sh_fall.set1f("u_time", t)
                sh_fall.set1f("u_fade", fall_fade)
                sh_fall.set3f("u_cam_pos", eye)
                sh_fall.set3f("u_core", pal["core"])
                sh_fall.set3f("u_mid", pal["mid"])
                sh_fall.set3f("u_velvet", pal["velvet"])
                glBindVertexArray(fall_vao)
                glDrawElements(GL_TRIANGLES, fall_count, GL_UNSIGNED_INT, None)

            # ====================================================
            # PASS 2B: 200 Volumetric 3D Bokeh Embers (Additive)
            # ====================================================
            glDepthMask(GL_FALSE)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            sh_ember.use()
            sh_ember.setmat4("u_view", view_mat)
            sh_ember.setmat4("u_proj", proj_mat)
            sh_ember.set1f("u_time", t)
            sh_ember.set1f("u_res_y", float(win_h))
            sh_ember.set3f("u_ember_col", pal["ember"])
            glBindVertexArray(ember_vao)
            glDrawArrays(GL_POINTS, 0, ember_count)
            glDepthMask(GL_TRUE)
            glDisable(GL_BLEND)

            # ====================================================
            # PASS 3 & 4: Dual-Pass HDR Separable Optical Bloom
            # ====================================================
            glDisable(GL_DEPTH_TEST)
            if bloom_on:
                bw, bh = fbo_b1.w, fbo_b1.h
                glViewport(0, 0, bw, bh)

                glBindFramebuffer(GL_FRAMEBUFFER, fbo_b1.fbo)
                sh_bright.use()
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, fbo_scene.tex)
                sh_bright.set1i("u_scene", 0)
                glBindVertexArray(empty_vao)
                glDrawArrays(GL_TRIANGLES, 0, 3)

                sh_blur.use()
                sh_blur.set1i("u_tex", 0)
                for _ in range(2):
                    glBindFramebuffer(GL_FRAMEBUFFER, fbo_b2.fbo)
                    glBindTexture(GL_TEXTURE_2D, fbo_b1.tex)
                    sh_blur.set2f("u_dir", 1.0 / bw, 0.0)
                    glDrawArrays(GL_TRIANGLES, 0, 3)

                    glBindFramebuffer(GL_FRAMEBUFFER, fbo_b1.fbo)
                    glBindTexture(GL_TEXTURE_2D, fbo_b2.tex)
                    sh_blur.set2f("u_dir", 0.0, 1.0 / bh)
                    glDrawArrays(GL_TRIANGLES, 0, 3)

            # ====================================================
            # PASS 5: Final Full-Resolution ACES Filmic Composite
            # ====================================================
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glViewport(0, 0, win_w, win_h)
            sh_comp.use()
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, fbo_scene.tex)
            sh_comp.set1i("u_scene", 0)
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, fbo_b1.tex)
            sh_comp.set1i("u_bloom", 1)
            sh_comp.set2f("u_res", float(win_w), float(win_h))
            sh_comp.set1f("u_bloom_strength", 0.56 if bloom_on else 0.0)
            sh_comp.set1f("u_diamond_mode", 1.0 if diamond_mode else 0.0)
            sh_comp.set1f("u_time", t)
            glBindVertexArray(empty_vao)
            glDrawArrays(GL_TRIANGLES, 0, 3)

            pygame.display.flip()

            title_timer += dt
            if title_timer >= 0.35:
                title_timer = 0.0
                mode_tag = "DIAMOND" if diamond_mode else "VELVET"
                pygame.display.set_caption(
                    f"ROYAL JOURI  |  {pal['name']}  |  {cam_names[cam_mode]}  |  {mode_tag}  |  "
                    f"{win_w}x{win_h}  {fps_smooth:4.1f} FPS  |  {renderer}"
                )
    finally:
        for f in (fbo_scene, fbo_b1, fbo_b2):
            f.destroy()
        audio.stop()
        pygame.quit()


if __name__ == "__main__":
    main()