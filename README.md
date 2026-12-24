# Jouri Rose — Real-Time 3D Cinema Engine

n![Jouri Rose Preview](assets/preview.png)
A procedural 3D botanical Damask (Jouri) Rose cinema experience written in Python, featuring both a **1080p OpenGL/GLSL GPU renderer** and a **TrueColor Unicode terminal renderer**, paired with a synthesized dark-cinematic orchestral soundtrack.

## Features
- **Procedural 3D Rose Anatomy:** 54 golden-angle (`137.5°`) spiral petals with GPU vertex morphing (closed bud to full bloom), peeling calyx sepals, curved stem with 10 thorns, serrated leaves, and 24 refractive 3D water dewdrops.
- **Custom GLSL Shaders:** Velvet Fresnel sheen, subsurface scattering, volumetric procedural smoke, 20 tumbling 3D falling petals, 200 bokeh embers, dual-pass HDR bloom, ACES filmic tone mapping, and an optional **Diamond-Art** mosaic mode.
- **Terminal Cinema Mode:** TrueColor half-block (`▀`) real-time 3D renderer running directly inside the shell.
- **Built-in Cinematic Audio:** Automatically generates a looping D-minor orchestral soundtrack via `numpy` + `pygame.mixer`, or plays any custom `music.mp3` / `.wav` / `.ogg` placed in the project folder.

## Installation (Debian / Ubuntu)
```bash
sudo apt update && sudo apt install -y python3-pygame python3-opengl python3-numpy
```

Or inside a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
```bash
# Launch 1080p GPU Edition (auto-detects NVIDIA PRIME offload on Linux)
./run.sh

# Launch Terminal Edition
./run.sh --terminal
```

## Controls
| Key / Input | Action |
| :--- | :--- |
| **Mouse Drag / Scroll** | Free 360° orbit & macro zoom (GPU edition) |
| **`F`** | Toggle Fullscreen / Windowed |
| **`R`** | Replay distant camera fly-in & bloom |
| **`V`** | Switch camera presets (`CINEMA` / `MACRO` / `360°` / `FREE`) |
| **`C`** | Cycle velvet color palettes |
| **`D`** | Toggle Diamond-Art crystalline mode |
| **`B`** | Toggle HDR Bloom |
| **`M`** | Mute / Unmute audio |
| **`Space`** | Pause / Resume animation & music |
| **`Q` / `Esc`** | Quit |
