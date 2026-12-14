"""Phase 0 probe: camera, microphone and speaker over WebRTC. NO MOTION: never touches motors.

Measures: time to first frame, frame rate and size, JPEG snapshot, mic format/levels,
speaker playback and the speaker->mic acoustic loop delay (a short 1 kHz beep).

Requires the GStreamer Rust webrtc plugin: GST_PLUGIN_PATH=<repo>/code/.gst-plugins
Usage: uv run python probe_media.py [out_dir]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from reachy_mini import ReachyMini

HOST = "10.42.0.1"
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out_dir.mkdir(parents=True, exist_ok=True)
res: dict[str, object] = {}

t = time.time()
with ReachyMini(host=HOST, connection_mode="network", media_backend="webrtc", timeout=20) as m:
    res["connect_s"] = round(time.time() - t, 2)
    md = m.media

    # --- video ---
    t = time.time()
    f = None
    while f is None and time.time() - t < 20:
        f = md.get_frame()
        time.sleep(0.01)
    res["first_frame_s"] = round(time.time() - t, 2)
    res["frame_shape"] = None if f is None else list(f.shape)
    if f is not None:
        n, last, t0 = 0, None, time.time()
        while time.time() - t0 < 5:
            g = md.get_frame()
            if g is not None and (last is None or not np.array_equal(g[::40, ::40], last)):
                n += 1
                last = g[::40, ::40].copy()
            time.sleep(0.002)
        res["distinct_frames_per_s"] = round(n / 5, 1)
        from PIL import Image

        Image.fromarray(np.ascontiguousarray(md.get_frame()[:, :, ::-1])).save(out_dir / "frame.jpg")  # BGR->RGB
        res["snapshot"] = str(out_dir / "frame.jpg")

    # --- audio in ---
    sr_in, ch_in = md.get_input_audio_samplerate(), md.get_input_channels()
    sr_out, ch_out = md.get_output_audio_samplerate(), md.get_output_channels()
    res["audio_in"] = {"rate": sr_in, "channels": ch_in}
    res["audio_out"] = {"rate": sr_out, "channels": ch_out}

    md.start_recording()
    md.start_playing()
    time.sleep(1.0)

    rec: list[tuple[float, np.ndarray]] = []

    def drain(seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            s = md.get_audio_sample()
            if s is not None:
                rec.append((time.time(), s))
            else:
                time.sleep(0.002)

    drain(2.0)  # ambient
    amb = np.concatenate([s for _, s in rec]) if rec else np.zeros((1, 1))
    res["ambient_rms_dbfs"] = round(float(20 * np.log10(np.sqrt(np.mean(amb**2)) + 1e-9)), 1)
    res["mic_chunk_shape"] = list(rec[0][1].shape) if rec else None

    # --- audio out: short beep, then listen for it ---
    dur = 1.0
    tt = np.arange(int(sr_out * dur)) / sr_out
    beep = (0.2 * np.sin(2 * np.pi * 1000 * tt) * np.hanning(tt.size)).astype(np.float32)
    beep = np.repeat(beep[:, None], ch_out, axis=1) if ch_out > 1 else beep
    rec.clear()
    t_push = time.time()
    md.push_audio_sample(beep)
    drain(2.0)
    md.stop_playing()
    md.stop_recording()

    if rec:
        ts = np.array([t for t, _ in rec])
        x = np.concatenate([s if s.ndim == 1 else s.mean(axis=1) for _, s in rec])
        sizes = [len(s) for _, s in rec]
        # time of each sample assuming chunks arrive at their receive time
        starts = np.repeat(ts, sizes) - np.concatenate([np.arange(k)[::-1] for k in sizes]) / sr_in
        win = int(sr_in * 0.02)
        k = np.arange(win) / sr_in
        ref = np.sin(2 * np.pi * 1000 * k)
        # 1 kHz energy per 20 ms window
        nwin = len(x) // win
        e = np.array([abs(np.dot(x[i * win:(i + 1) * win], ref)) for i in range(nwin)])
        base = np.median(e) + 1e-9
        hit = np.argmax(e > base * 8) if (e > base * 8).any() else None
        res["beep_peak_over_noise_db"] = round(float(20 * np.log10(e.max() / base)), 1)
        res["speaker_to_mic_delay_ms"] = None if hit is None else round((starts[hit * win] - t_push) * 1000)
        # 1 kHz level per 100 ms relative to the median, to see if/when the beep arrives
        per100 = [round(float(20 * np.log10(e[i:i + 5].max() / base)), 1) for i in range(0, len(e) - 4, 5)]
        res["beep_1khz_db_per_100ms"] = per100

print(json.dumps(res, indent=2))
