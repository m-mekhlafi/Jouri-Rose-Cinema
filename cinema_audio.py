import math
import os
import time
import numpy as np
import pygame

TAU = 2.0 * math.pi


def _midi_hz(note):
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def _synthesize_cinematic_score(sr=44100):
    """
    Synthesizes a 24-second seamlessly-looping stereo dark-cinematic score
    in D minor (lush detuned strings + sub-bass + echoing piano + hall reverb).
    """
    dur = 24.0
    n = int(sr * dur)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    # 4 emotional cinematic chords (6 seconds each): Dm9 -> BbMaj7 -> Fadd9 -> A7
    chords = [
        (0.0,  [38, 45, 50, 53, 57, 64]),  # Dm9
        (6.0,  [34, 41, 46, 50, 53, 57]),  # BbMaj7
        (12.0, [41, 48, 53, 55, 57, 60]),  # Fadd9
        (18.0, [33, 40, 45, 49, 52, 55]),  # A7
    ]

    # Smooth overlapping raised-cosine pad envelope (7.6s segment -> 1.6s crossfade)
    seg_len = int(sr * 7.6)
    t_seg = np.arange(seg_len, dtype=np.float32) / float(sr)
    n_fade = int(sr * 1.6)
    n_sus = seg_len - 2 * n_fade
    fade_in = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n_fade, dtype=np.float32))
    fade_out = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, n_fade, dtype=np.float32))
    env_pad = np.concatenate([fade_in, np.ones(n_sus, dtype=np.float32), fade_out])

    # Slow orchestral breathing swell
    swell = 0.82 + 0.18 * np.sin(TAU * 0.22 * t_seg)

    # --- Layer 1: Warm Detuned String Pad + Sub-Bass Drone ---
    for start_s, notes in chords:
        start_idx = int(start_s * sr)
        idx = (start_idx + np.arange(seg_len, dtype=np.int64)) % n
        seg_l = np.zeros(seg_len, dtype=np.float32)
        seg_r = np.zeros(seg_len, dtype=np.float32)

        for ni, midi_n in enumerate(notes):
            f = _midi_hz(midi_n)
            if ni == 0:
                # Deep cinematic sub-bass foundation (centered)
                sub = 0.22 * np.sin(TAU * f * t_seg) + 0.08 * np.sin(TAU * (f * 2.0) * t_seg)
                seg_l += sub
                seg_r += sub
            else:
                # Stereo detuned string voices (warm shimmer without harshness)
                vib = 0.0022 * np.sin(TAU * (4.2 + 0.25 * ni) * t_seg + ni)
                w_l = TAU * (f * 0.9975) * t_seg + vib
                w_r = TAU * (f * 1.0025) * t_seg - vib
                voice_l = 0.085 * (np.sin(w_l) + 0.28 * np.sin(2.0 * w_l) + 0.09 * np.sin(3.0 * w_l))
                voice_r = 0.085 * (np.sin(w_r) + 0.28 * np.sin(2.0 * w_r) + 0.09 * np.sin(3.0 * w_r))

                pan = 0.35 + 0.30 * ((ni % 3) / 2.0)
                seg_l += voice_l * (1.0 - pan * 0.4) + voice_r * (pan * 0.25)
                seg_r += voice_r * (1.0 - (1.0 - pan) * 0.4) + voice_l * ((1.0 - pan) * 0.25)

        shaped_l = seg_l * env_pad * swell
        shaped_r = seg_r * env_pad * swell
        left[idx] += shaped_l
        right[idx] += shaped_r

    # --- Layer 2: Delicate Echoing Piano / Harp Melody (D Minor) ---
    melody = [
        (0.5,  76, 0.70), (2.0,  77, 0.80), (3.5,  74, 0.75), (5.0,  69, 0.65),
        (6.5,  74, 0.75), (8.0,  77, 0.85), (9.5,  81, 0.80), (11.0, 74, 0.65),
        (12.5, 79, 0.80), (14.0, 77, 0.75), (15.5, 76, 0.70), (17.0, 72, 0.68),
        (18.5, 76, 0.82), (20.0, 73, 0.78), (21.5, 69, 0.70), (22.75, 73, 0.72),
    ]
    note_len = int(sr * 3.8)
    t_n = np.arange(note_len, dtype=np.float32) / float(sr)
    env_p = (1.0 - np.exp(-t_n * 65.0)) * np.exp(-t_n * 1.15)
    env_p *= np.linspace(1.0, 0.0, note_len, dtype=np.float32) ** 0.35

    for onset, midi_n, vel in melody:
        f = _midi_hz(midi_n)
        w = TAU * f * t_n
        tone = (
                       np.sin(w)
                       + 0.34 * np.sin(2.0 * w) * np.exp(-t_n * 1.8)
                       + 0.11 * np.sin(3.0 * w) * np.exp(-t_n * 3.4)
               ) * env_p * (0.13 * vel)

        start_idx = int(onset * sr)
        idx = (start_idx + np.arange(note_len, dtype=np.int64)) % n
        pan = 0.5 + 0.25 * math.sin(onset * 0.7)
        left[idx] += tone * (1.0 - pan * 0.45)
        right[idx] += tone * (0.55 + pan * 0.45)

    # --- Layer 3: Lush Circular Stereo Hall Reverb ---
    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)
    taps_l = ((0.19, 0.34), (0.37, 0.25), (0.61, 0.18), (0.93, 0.12), (1.37, 0.07))
    taps_r = ((0.23, 0.34), (0.43, 0.25), (0.71, 0.18), (1.07, 0.12), (1.51, 0.07))
    for d_s, g in taps_l:
        wet_l += np.roll(right, int(d_s * sr)) * g
    for d_s, g in taps_r:
        wet_r += np.roll(left, int(d_s * sr)) * g

    # Darken reverb tail with 3 fast smoothing passes (silkier cinema hall tone)
    for _ in range(3):
        wet_l = 0.25 * np.roll(wet_l, -1) + 0.50 * wet_l + 0.25 * np.roll(wet_l, 1)
        wet_r = 0.25 * np.roll(wet_r, -1) + 0.50 * wet_r + 0.25 * np.roll(wet_r, 1)

    mix_l = left + wet_l * 0.55
    mix_r = right + wet_r * 0.55

    # Soft analog tape saturation + safe headroom normalization
    stereo = np.column_stack([mix_l, mix_r])
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = np.tanh((stereo / peak) * 1.15) * 0.84
    return np.ascontiguousarray(stereo * 32767.0, dtype=np.int16)


class CinemaAudio:
    def __init__(self, music_file=None, volume=0.72):
        self.volume = volume
        self.muted = False
        self.active = False
        self.mode = None
        self.sound = None
        self.channel = None
        self.source_label = "OFF"

        try:
            if pygame.mixer.get_init() is not None:
                pygame.mixer.quit()
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
        except pygame.error as e:
            print(f"  [AUDIO] Disabled (mixer init failed: {e})")
            return

        # 1) Look for a custom audio file in the same folder
        candidates = [music_file] if music_file else [
            "music.mp3", "music.ogg", "music.wav", "music.flac",
            "theme.mp3", "theme.ogg", "theme.wav",
        ]
        base_dir = os.path.dirname(os.path.abspath(__file__))
        found = None
        for name in candidates:
            if not name:
                continue
            path = name if os.path.isabs(name) else os.path.join(base_dir, name)
            if os.path.isfile(path):
                found = path
                break

        if found:
            try:
                pygame.mixer.music.load(found)
                pygame.mixer.music.set_volume(self.volume)
                self.mode = "file"
                self.source_label = os.path.basename(found)
                self.active = True
                return
            except pygame.error as e:
                print(f"  [AUDIO] Could not load {found}: {e} — falling back to built-in score.")

        # 2) Synthesize built-in cinematic soundtrack
        buf = _synthesize_cinematic_score(sr=44100)
        self.sound = pygame.mixer.Sound(buffer=buf.tobytes())
        self.sound.set_volume(self.volume)
        self.mode = "synth"
        self.source_label = "BUILT-IN CINEMA SCORE (Dm)"
        self.active = True

    def start(self, fade_ms=2800):
        if not self.active:
            return
        if self.mode == "file":
            pygame.mixer.music.play(loops=-1, fade_ms=fade_ms)
        elif self.mode == "synth":
            self.channel = self.sound.play(loops=-1, fade_ms=fade_ms)

    def set_paused(self, paused):
        if not self.active:
            return
        if self.mode == "file":
            pygame.mixer.music.pause() if paused else pygame.mixer.music.unpause()
        elif self.channel is not None:
            self.channel.pause() if paused else self.channel.unpause()

    def toggle_mute(self):
        if not self.active:
            return False
        self.muted = not self.muted
        vol = 0.0 if self.muted else self.volume
        if self.mode == "file":
            pygame.mixer.music.set_volume(vol)
        elif self.channel is not None:
            self.channel.set_volume(vol)
        return self.muted

    def stop(self, fadeout_ms=900):
        if not self.active:
            return
        if self.mode == "file":
            pygame.mixer.music.fadeout(fadeout_ms)
        elif self.channel is not None:
            self.channel.fadeout(fadeout_ms)
        time.sleep(min(fadeout_ms, 350) / 1000.0)
        pygame.mixer.quit()


if __name__ == "__main__":
    print("Generating cinematic soundtrack...")
    audio = CinemaAudio()
    print(f"Playing: {audio.source_label} (Ctrl+C to stop)")
    audio.start(fade_ms=2000)
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        audio.stop()