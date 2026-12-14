#!/usr/bin/env python3
"""Voice-cloning TTS bake-off: compare XTTS-v2, Chatterbox Multilingual, and Piper bilingual baseline.

Usage (from code/backend):
    uv run python ../scripts/clone_bakeoff.py \\
        --reference ../code/.voices/reference/dev_reference.wav \\
        --out /tmp/clone-bakeoff \\
        --engines xtts,chatterbox
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "code" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from reachy_assistant.voice.bilingual import BilingualTTS, Glossary  # noqa: E402
from reachy_assistant.voice.clone import (  # noqa: E402
    ChatterboxClone,
    CloneKind,
    LangView,
    XTTSClone,
    make_clone_engine,
    prepare_reference,
)

TEST_SENTENCES: list[str] = [
    "Met Docker draai je een applicatie in een container, zodat ze overal hetzelfde werkt.",
    "Een REST API stuurt meestal JSON terug na een GET request.",
    "Als je een pull request maakt, kan je collega je code nakijken voor je hem samenvoegt.",
    "In Java maak je eerst een class aan, en daarna een object van die class.",
    "Proxmox is een gratis hypervisor waarmee je virtuele machines en containers beheert.",
    "Goeiemorgen allemaal, vandaag gaan we samen een kleine webapplicatie bouwen.",
]

ENGINE_IMPORT_PROBE: dict[CloneKind, str] = {
    "xtts": "TTS",
    "chatterbox": "chatterbox",
}


def _write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(pcm, dtype=np.float32).reshape(-1), -1.0, 1.0)
    wavfile.write(path, sample_rate, np.round(clipped * 32767.0).astype(np.int16))


def _cuda_sync_if_available() -> None:
    if importlib.util.find_spec("torch") is None:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _cuda_reset_peak() -> None:
    if importlib.util.find_spec("torch") is None:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak_mib() -> float | None:
    if importlib.util.find_spec("torch") is None:
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)


def _cuda_cleanup() -> None:
    gc.collect()
    if importlib.util.find_spec("torch") is None:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_piper_baseline(
    out_dir: Path,
    glossary: Glossary,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from reachy_assistant.config import TTSConfig
    from reachy_assistant.voice.tts import PiperTTS

    t0 = time.perf_counter()
    nl = PiperTTS(TTSConfig(voice="nl_BE-nathalie-medium"))
    en = PiperTTS(TTSConfig(voice="en_US-amy-medium"))
    bilingual = BilingualTTS(nl, en, glossary, tagger=None)
    load_s = time.perf_counter() - t0

    t_warm = time.perf_counter()
    _ = bilingual.synthesize("Hallo.")
    warmup_s = time.perf_counter() - t_warm

    rows: list[dict[str, Any]] = []
    for idx, sentence in enumerate(TEST_SENTENCES, start=1):
        t_start = time.perf_counter()
        audio = bilingual.synthesize(sentence)
        synth_s = time.perf_counter() - t_start
        audio_s = len(audio) / float(bilingual.sample_rate) if bilingual.sample_rate > 0 else 0.0
        rtf = synth_s / audio_s if audio_s > 0 else 0.0
        fname = f"piper_bilingual_{idx}.wav"
        _write_wav(out_dir / fname, audio, bilingual.sample_rate)
        rows.append(
            {
                "engine": "piper",
                "variant": "bilingual",
                "sentence": idx,
                "synth_s": synth_s,
                "audio_s": audio_s,
                "rtf": rtf,
                "wav": fname,
            }
        )
        print(f"[piper] bilingual #{idx}: synth={synth_s:.3f}s audio={audio_s:.2f}s RTF={rtf:.3f} -> {fname}")

    summary = {
        "engine": "piper",
        "device": "cpu (ONNX)",
        "sample_rate": bilingual.sample_rate,
        "load_s": load_s,
        "warmup_s": warmup_s,
        "peak_vram_mib": None,
    }
    return summary, rows


def _run_clone_engine(
    kind: CloneKind,
    prepared_ref: Path,
    out_dir: Path,
    glossary: Glossary,
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _cuda_reset_peak()

    engine = make_clone_engine(kind, reference_wav=prepared_ref, device=device)
    assert isinstance(engine, (XTTSClone, ChatterboxClone))

    t0 = time.perf_counter()
    engine.load()
    _cuda_sync_if_available()
    load_s = time.perf_counter() - t0

    t_warm = time.perf_counter()
    engine.warmup()
    _cuda_sync_if_available()
    warmup_s = time.perf_counter() - t_warm

    bilingual = BilingualTTS(
        LangView(engine, "nl"),
        LangView(engine, "en"),
        glossary,
        tagger=None,
    )

    rows: list[dict[str, Any]] = []
    for idx, sentence in enumerate(TEST_SENTENCES, start=1):
        # (a) whole: full Dutch sentence synthesized directly with lang="nl"
        _cuda_sync_if_available()
        t_start = time.perf_counter()
        whole_audio = engine.synthesize_lang(sentence, "nl")
        _cuda_sync_if_available()
        whole_s = time.perf_counter() - t_start
        whole_len = len(whole_audio) / float(engine.sample_rate) if engine.sample_rate > 0 else 0.0
        whole_rtf = whole_s / whole_len if whole_len > 0 else 0.0
        whole_name = f"{kind}_whole_{idx}.wav"
        _write_wav(out_dir / whole_name, whole_audio, engine.sample_rate)
        rows.append(
            {
                "engine": kind,
                "variant": "whole",
                "sentence": idx,
                "synth_s": whole_s,
                "audio_s": whole_len,
                "rtf": whole_rtf,
                "wav": whole_name,
            }
        )
        print(
            f"[{kind}] whole #{idx}: synth={whole_s:.3f}s audio={whole_len:.2f}s "
            f"RTF={whole_rtf:.3f} -> {whole_name}"
        )

        # (b) split: BilingualTTS with same cloned voice, English segments in lang="en"
        _cuda_sync_if_available()
        t_start = time.perf_counter()
        split_audio = bilingual.synthesize(sentence)
        _cuda_sync_if_available()
        split_s = time.perf_counter() - t_start
        split_len = len(split_audio) / float(bilingual.sample_rate) if bilingual.sample_rate > 0 else 0.0
        split_rtf = split_s / split_len if split_len > 0 else 0.0
        split_name = f"{kind}_split_{idx}.wav"
        _write_wav(out_dir / split_name, split_audio, bilingual.sample_rate)
        rows.append(
            {
                "engine": kind,
                "variant": "split",
                "sentence": idx,
                "synth_s": split_s,
                "audio_s": split_len,
                "rtf": split_rtf,
                "wav": split_name,
            }
        )
        print(
            f"[{kind}] split #{idx}: synth={split_s:.3f}s audio={split_len:.2f}s "
            f"RTF={split_rtf:.3f} -> {split_name}"
        )

    peak_vram = _cuda_peak_mib() if engine.device.startswith("cuda") else None
    summary = {
        "engine": kind,
        "device": engine.device,
        "sample_rate": engine.sample_rate,
        "load_s": load_s,
        "warmup_s": warmup_s,
        "peak_vram_mib": peak_vram,
    }

    del bilingual, engine
    _cuda_cleanup()
    return summary, rows


def _render_report(
    out_dir: Path,
    reference_wav: Path,
    prepared_ref: Path,
    glossary_path: Path,
    summaries: dict[str, dict[str, Any]],
    rows_by_engine: dict[str, list[dict[str, Any]]],
    skipped: list[str],
) -> str:
    order = ["piper", "xtts", "chatterbox"]
    ordered_engines = [e for e in order if e in summaries] + [e for e in summaries if e not in order]

    lines: list[str] = [
        "# Voice-Cloning TTS Bake-Off Report",
        "",
        f"- **Reference WAV**: `{reference_wav}`",
        f"- **Prepared reference**: `{prepared_ref}` (mono 24 kHz, trimmed, peak-normalized)",
        f"- **Glossary**: `{glossary_path}`",
        "",
        "## Test Sentences",
        "",
    ]
    for idx, sent in enumerate(TEST_SENTENCES, start=1):
        lines.append(f"{idx}. {sent}")

    lines.extend(
        [
            "",
            "## Engine Summary",
            "",
            "| Engine | Device | Sample Rate (Hz) | Load Time (s) | Warmup Time (s) "
            "| Peak GPU VRAM (MiB) | Mean RTF (whole) | Mean RTF (split / bilingual) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for eng in ordered_engines:
        s = summaries[eng]
        eng_rows = rows_by_engine.get(eng, [])
        whole_rtfs = [r["rtf"] for r in eng_rows if r["variant"] == "whole"]
        split_rtfs = [r["rtf"] for r in eng_rows if r["variant"] in ("split", "bilingual")]
        whole_mean = f"{float(np.mean(whole_rtfs)):.3f}" if whole_rtfs else "—"
        split_mean = f"{float(np.mean(split_rtfs)):.3f}" if split_rtfs else "—"
        vram_str = f"{s['peak_vram_mib']:.1f}" if s.get("peak_vram_mib") is not None else "N/A (CPU)"
        lines.append(
            f"| `{eng}` | {s['device']} | {s['sample_rate']} | {s['load_s']:.2f} | "
            f"{s['warmup_s']:.2f} | {vram_str} | {whole_mean} | {split_mean} |"
        )

    if skipped:
        lines.extend(
            [
                "",
                f"> Skipped unavailable engines in this run: {', '.join(f'`{e}`' for e in skipped)}",
            ]
        )

    lines.extend(
        [
            "",
            "## Per-Sentence Results (Warm Synthesis)",
            "",
            "| Engine | Variant | Sentence | Synth Time (s) | Audio Length (s) | RTF | File |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for eng in ordered_engines:
        for r in rows_by_engine.get(eng, []):
            lines.append(
                f"| `{r['engine']}` | {r['variant']} | {r['sentence']} | "
                f"{r['synth_s']:.3f} | {r['audio_s']:.2f} | {r['rtf']:.3f} | `{r['wav']}` |"
            )

    lines.append("")
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run voice-cloning TTS bake-off.")
    parser.add_argument("--reference", type=Path, required=True, help="Input reference WAV file.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for WAVs and report.md.")
    parser.add_argument(
        "--engines",
        type=str,
        default="xtts,chatterbox",
        help="Comma-separated clone engines to run (subset of xtts,chatterbox).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    parser.add_argument(
        "--glossary",
        type=Path,
        default=REPO_ROOT / "config" / "glossary.yaml",
        help="Path to glossary.yaml for split/bilingual variants.",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip the Piper Dutch+English baseline (useful when merging a second venv run).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prepared_ref = prepare_reference(args.reference.resolve(), out_dir / "prepared_reference.wav")
    glossary = Glossary.load(args.glossary)

    metrics_path = out_dir / "metrics.json"
    if metrics_path.is_file():
        stored = json.loads(metrics_path.read_text(encoding="utf-8"))
        summaries: dict[str, dict[str, Any]] = dict(stored.get("summaries", {}))
        rows_by_engine: dict[str, list[dict[str, Any]]] = dict(stored.get("rows_by_engine", {}))
    else:
        summaries = {}
        rows_by_engine = {}

    if not args.no_baseline:
        if importlib.util.find_spec("piper") is not None or importlib.util.find_spec("piper_tts") is not None:
            print("=== Running baseline: Piper bilingual (nl_BE-nathalie-medium + en_US-amy-medium) ===")
            s, r = _run_piper_baseline(out_dir, glossary)
            summaries["piper"] = s
            rows_by_engine["piper"] = r
        else:
            print("Skipping Piper baseline: piper-tts is not installed in this environment.")

    requested = [e.strip().lower() for e in args.engines.split(",") if e.strip()]
    skipped: list[str] = []
    for name in requested:
        if name not in ENGINE_IMPORT_PROBE:
            raise SystemExit(f"Unknown engine {name!r}; expected a subset of xtts,chatterbox")
        kind: CloneKind = "xtts" if name == "xtts" else "chatterbox"
        probe = ENGINE_IMPORT_PROBE[kind]
        if importlib.util.find_spec(probe) is None:
            print(f"Skipping {kind}: package {probe!r} is not installed in this environment.")
            skipped.append(kind)
            continue
        print(f"=== Running clone engine: {kind} (device={args.device}) ===")
        s, r = _run_clone_engine(kind, prepared_ref, out_dir, glossary, device=args.device)
        summaries[kind] = s
        rows_by_engine[kind] = r

    metrics_path.write_text(
        json.dumps({"summaries": summaries, "rows_by_engine": rows_by_engine}, indent=2),
        encoding="utf-8",
    )
    _render_report(
        out_dir=out_dir,
        reference_wav=args.reference.resolve(),
        prepared_ref=prepared_ref,
        glossary_path=args.glossary.resolve(),
        summaries=summaries,
        rows_by_engine=rows_by_engine,
        skipped=[e for e in skipped if e not in summaries],
    )
    print(f"\nBake-off complete. Report written to: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
