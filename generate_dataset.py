#!/usr/bin/env python3
"""
Synthetic audio dataset generator for Moshi fine-tuning.

Loads a HuggingFace dataset in ShareGPT messages format, generates stereo
audio for each conversation using OpenAI-compatible TTS voices, and produces
the JSONL + per-sample alignment JSON files expected by the training pipeline.

Output layout:
    <output_dir>/
        dataset.jsonl          <- index consumed by train.py data.train_data
        audio/
            sample_000000.wav  <- stereo: ch0=assistant, ch1=user
            sample_000000.json <- word-level alignments

Usage example:
    python generate_dataset.py \\
        --hf_dataset teknium/OpenHermes-2.5 \\
        --output_dir ./data/synthetic \\
        --user_voice alloy \\
        --assistant_voice nova \\
        --interruption_prob 0.2
"""

import argparse
import json
import logging
import os
import random
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("generate_dataset")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SPEAKER_MAIN = "SPEAKER_MAIN"   # assistant – the channel the model is trained on
SPEAKER_OTHER = "SPEAKER_OTHER"  # user

# OpenAI PCM TTS always returns 24 kHz mono 16-bit PCM
TTS_NATIVE_RATE = 24_000

# Silence inserted between speaker turns (samples at the native rate)
INTER_TURN_SILENCE_SEC = 0.3

# Overlap when an interruption occurs – user starts this many seconds
# before the (cut) assistant audio ends to simulate natural interruption.
INTERRUPTION_OVERLAP_SEC = 0.4


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class GeneratorConfig:
    hf_dataset: str
    output_dir: Path
    hf_split: str = "train"
    hf_messages_field: str = "conversations"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    tts_model: str = "tts-1"
    user_voice: str = "alloy"
    assistant_voice: str = "nova"

    interruption_prob: float = 0.2

    sample_rate: int = TTS_NATIVE_RATE  # output sample rate
    max_samples: int = -1               # -1 = all
    seed: int = 42

    align_with_whisper: bool = True
    whisper_model: str = "base"


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------
SENTENCE_SPLITTER = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    parts = SENTENCE_SPLITTER.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def split_words(text: str) -> list[str]:
    return [w for w in text.split() if w]


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
def tts_to_float32(client, text: str, voice: str, model: str) -> np.ndarray:
    """Call the TTS endpoint and return a float32 numpy array (mono, 24 kHz)."""
    response = client.audio.speech.create(
        model=model,
        voice=voice,
        input=text,
        response_format="pcm",  # raw 16-bit PCM, 24 kHz, mono
    )
    pcm = np.frombuffer(response.content, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def resample(audio: np.ndarray, orig_rate: int, target_rate: int) -> np.ndarray:
    """Simple polyphase resample using scipy (only called when rates differ)."""
    if orig_rate == target_rate:
        return audio
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(orig_rate, target_rate)
    return resample_poly(audio, target_rate // g, orig_rate // g).astype(np.float32)


# ---------------------------------------------------------------------------
# Alignment helpers
# ---------------------------------------------------------------------------
def _simple_alignments(
    text: str, start_sec: float, end_sec: float, speaker: str
) -> list[tuple]:
    """Distribute words evenly across the audio segment (fallback)."""
    words = split_words(text)
    if not words:
        return []
    duration = max(end_sec - start_sec, 1e-6)
    step = duration / len(words)
    return [
        (word, (start_sec + i * step, start_sec + (i + 1) * step), speaker)
        for i, word in enumerate(words)
    ]


def _whisper_alignments(
    audio_at_native: np.ndarray,
    speaker: str,
    start_offset_sec: float,
    w_model,
    native_rate: int,
) -> list[tuple]:
    """Run whisper_timestamped and return word-level alignments."""
    import whisper_timestamped as whisper_ts

    # Whisper expects 16 kHz
    audio_16k = resample(audio_at_native, native_rate, 16_000)
    dur = len(audio_16k) / 16_000
    result = whisper_ts.transcribe(
        w_model,
        audio_16k,
        language="en",
        vad="auditok" if dur > 10 else None,
        best_of=5,
        beam_size=5,
        temperature=(0.0, 0.2, 0.4),
        verbose=None,
    )
    alignments = []
    for seg in result.get("segments", []):
        for word_info in seg.get("words", []):
            alignments.append((
                word_info["text"],
                (
                    word_info["start"] + start_offset_sec,
                    word_info["end"] + start_offset_sec,
                ),
                speaker,
            ))
    return alignments


# ---------------------------------------------------------------------------
# Core conversation processor
# ---------------------------------------------------------------------------
def _get_alignments(
    audio: np.ndarray,
    text: str,
    speaker: str,
    start_sec: float,
    cfg: GeneratorConfig,
    w_model,
) -> list[tuple]:
    if w_model is not None and cfg.align_with_whisper:
        aligns = _whisper_alignments(audio, speaker, start_sec, w_model, cfg.sample_rate)
        if not aligns:
            # Whisper returned nothing (very short clips etc.) – fall back
            aligns = _simple_alignments(text, start_sec, start_sec + len(audio) / cfg.sample_rate, speaker)
    else:
        end_sec = start_sec + len(audio) / cfg.sample_rate
        aligns = _simple_alignments(text, start_sec, end_sec, speaker)
    return aligns


def process_conversation(
    messages: list[dict],
    client,
    cfg: GeneratorConfig,
    rng: random.Random,
    w_model,
) -> tuple[np.ndarray, np.ndarray, list, float]:
    """
    Convert a list of ShareGPT messages into a stereo audio conversation.

    Returns
    -------
    main_audio  : float32 numpy array for the assistant channel
    other_audio : float32 numpy array for the user channel
    alignments  : list of (word, (t_start, t_end), speaker)
    duration    : total duration in seconds
    """
    sr = cfg.sample_rate
    silence_samples = int(INTER_TURN_SILENCE_SEC * sr)
    overlap_samples = int(INTERRUPTION_OVERLAP_SEC * sr)

    # Determine which turns are assistant turns (for interruption targeting)
    assistant_indices = [
        i for i, m in enumerate(messages)
        if m.get("from", m.get("role", "")).lower() in ("gpt", "assistant")
    ]

    # Decide on interruption: pick the *last* assistant turn that has a
    # subsequent user turn after it.
    interrupt_turn_idx: Optional[int] = None
    if rng.random() < cfg.interruption_prob and len(assistant_indices) >= 1:
        for ai in reversed(assistant_indices):
            # Check there is a user turn after this assistant turn
            has_next_user = any(
                m.get("from", m.get("role", "")).lower() in ("human", "user")
                for m in messages[ai + 1:]
            )
            if has_next_user:
                interrupt_turn_idx = ai
                break

    # ---- accumulate per-channel audio segments ----
    # Each entry: (start_sample: int, audio: np.ndarray)
    main_segments: list[tuple[int, np.ndarray]] = []
    other_segments: list[tuple[int, np.ndarray]] = []
    alignments: list[tuple] = []

    current_sample = 0  # write cursor (shared timeline)

    for turn_idx, msg in enumerate(messages):
        role = msg.get("from", msg.get("role", "")).lower()
        text = msg.get("value", msg.get("content", "")).strip()
        if not text:
            continue

        is_assistant = role in ("gpt", "assistant")
        is_user = role in ("human", "user")
        if not (is_assistant or is_user):
            continue

        voice = cfg.assistant_voice if is_assistant else cfg.user_voice
        speaker = SPEAKER_MAIN if is_assistant else SPEAKER_OTHER

        # ---- Interruption: cut this assistant turn mid-sentence ----
        if turn_idx == interrupt_turn_idx:
            sentences = split_sentences(text)

            # Need at least 2 sentences to make a meaningful cut
            if len(sentences) >= 2:
                # Choose a sentence at which the interruption happens.
                # The assistant will speak sentences 0..interrupt_at fully,
                # then begin sentence (interrupt_at+1) and stop mid-word.
                interrupt_at = rng.randint(0, len(sentences) - 2)
                full_part = " ".join(sentences[: interrupt_at + 1])
                partial_sentence = sentences[interrupt_at + 1]

                words = split_words(partial_sentence)
                # Cut somewhere between word 1 and the second-to-last word
                cut_word = rng.randint(1, max(1, len(words) - 1))
                partial_part = " ".join(words[:cut_word])

                tts_text = (full_part + " " + partial_part).strip()
            else:
                # Only one sentence: cut it at a random word
                words = split_words(text)
                cut_word = rng.randint(1, max(1, len(words) - 1))
                tts_text = " ".join(words[:cut_word])

            logger.debug("  [interrupt] assistant tts: %r", tts_text[:80])
            audio = tts_to_float32(client, tts_text, voice, cfg.tts_model)
            audio = resample(audio, TTS_NATIVE_RATE, sr)

            start_sec = current_sample / sr
            aligns = _get_alignments(audio, tts_text, speaker, start_sec, cfg, w_model)
            alignments.extend(aligns)
            main_segments.append((current_sample, audio))

            # Advance cursor: user will start OVERLAP_SAMPLES before end
            assistant_end = current_sample + len(audio)
            current_sample = max(current_sample, assistant_end - overlap_samples)
            # (no silence between turns – the overlap IS the interruption)
            continue

        # ---- Normal turn ----
        logger.debug("  [turn %d %s] tts: %r", turn_idx, speaker, text[:80])
        audio = tts_to_float32(client, text, voice, cfg.tts_model)
        audio = resample(audio, TTS_NATIVE_RATE, sr)

        start_sec = current_sample / sr
        aligns = _get_alignments(audio, text, speaker, start_sec, cfg, w_model)
        alignments.extend(aligns)

        if is_assistant:
            main_segments.append((current_sample, audio))
        else:
            other_segments.append((current_sample, audio))

        current_sample += len(audio) + silence_samples

    total_samples = current_sample
    if total_samples == 0:
        return np.zeros(1, np.float32), np.zeros(1, np.float32), [], 0.0

    # ---- Build flat channel arrays ----
    main_audio = np.zeros(total_samples, dtype=np.float32)
    other_audio = np.zeros(total_samples, dtype=np.float32)

    for start, seg in main_segments:
        end = min(start + len(seg), total_samples)
        main_audio[start:end] = seg[: end - start]

    for start, seg in other_segments:
        end = min(start + len(seg), total_samples)
        other_audio[start:end] = seg[: end - start]

    duration = total_samples / sr
    return main_audio, other_audio, alignments, duration


# ---------------------------------------------------------------------------
# WAV writer
# ---------------------------------------------------------------------------
def write_stereo_wav(path: Path, ch0: np.ndarray, ch1: np.ndarray, sample_rate: int):
    """Write two float32 arrays as a stereo 16-bit PCM WAV file."""
    n = max(len(ch0), len(ch1))
    ch0_i = (np.clip(ch0, -1.0, 1.0) * 32767).astype(np.int16)
    ch1_i = (np.clip(ch1, -1.0, 1.0) * 32767).astype(np.int16)

    # Interleave: L R L R ...
    interleaved = np.empty(2 * n, dtype=np.int16)
    interleaved[0::2] = ch0_i
    interleaved[1::2] = ch1_i

    with wave.open(str(path), "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())


# ---------------------------------------------------------------------------
# Dataset field normalisation
# ---------------------------------------------------------------------------
def extract_messages(sample: dict, field: str) -> list[dict]:
    """Pull the messages list out of a dataset row."""
    # Try the configured field first
    msgs = sample.get(field)
    if msgs:
        return list(msgs)
    # Fallback: common alternative field names
    for alt in ("messages", "conversations", "conversation", "turns", "dialog"):
        if alt in sample and sample[alt]:
            return list(sample[alt])
    return []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic Moshi-format audio dataset from HF ShareGPT data."
    )
    # Dataset
    parser.add_argument("--hf_dataset", required=True, help="HuggingFace dataset repo id")
    parser.add_argument("--hf_split", default="train", help="Dataset split (default: train)")
    parser.add_argument(
        "--hf_messages_field",
        default="conversations",
        help="Field name containing the messages list (default: conversations)",
    )
    # Output
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="Maximum number of samples to generate (-1 = all, default: -1)",
    )
    # OpenAI / TTS
    parser.add_argument(
        "--openai_api_key",
        default="",
        help="OpenAI API key. Falls back to OPENAI_API_KEY env var.",
    )
    parser.add_argument(
        "--openai_base_url",
        default="https://api.openai.com/v1",
        help="Base URL for OpenAI-compatible API (default: https://api.openai.com/v1)",
    )
    parser.add_argument(
        "--tts_model",
        default="tts-1",
        help="TTS model name (default: tts-1)",
    )
    parser.add_argument(
        "--user_voice",
        default="alloy",
        help="TTS voice for user turns (default: alloy)",
    )
    parser.add_argument(
        "--assistant_voice",
        default="nova",
        help="TTS voice for assistant turns (default: nova)",
    )
    # Interruptions
    parser.add_argument(
        "--interruption_prob",
        type=float,
        default=0.2,
        help="Fraction of samples that contain an interruption (default: 0.2)",
    )
    # Audio
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=TTS_NATIVE_RATE,
        help=f"Output sample rate in Hz (default: {TTS_NATIVE_RATE})",
    )
    # Alignment
    parser.add_argument(
        "--align_with_whisper",
        action="store_true",
        help="Use whisper_timestamped for word-level alignment (recommended)",
    )
    parser.add_argument(
        "--whisper_model",
        default="base",
        help="Whisper model size used for alignment (default: base)",
    )
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = GeneratorConfig(
        hf_dataset=args.hf_dataset,
        output_dir=args.output_dir,
        hf_split=args.hf_split,
        hf_messages_field=args.hf_messages_field,
        openai_api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY", ""),
        openai_base_url=args.openai_base_url,
        tts_model=args.tts_model,
        user_voice=args.user_voice,
        assistant_voice=args.assistant_voice,
        interruption_prob=args.interruption_prob,
        sample_rate=args.sample_rate,
        max_samples=args.max_samples,
        seed=args.seed,
        align_with_whisper=args.align_with_whisper,
        whisper_model=args.whisper_model,
    )

    if not cfg.openai_api_key:
        parser.error(
            "No OpenAI API key found. Pass --openai_api_key or set the OPENAI_API_KEY env var."
        )

    rng = random.Random(cfg.seed)

    # ---- OpenAI client ----
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("openai package not installed. Run: pip install openai")

    client = OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url)

    # ---- Whisper model ----
    w_model = None
    if cfg.align_with_whisper:
        try:
            import whisper_timestamped as whisper_ts
            logger.info("Loading whisper model '%s' for alignment ...", cfg.whisper_model)
            w_model = whisper_ts.load_model(cfg.whisper_model)
        except ImportError:
            logger.warning(
                "whisper_timestamped not available – falling back to simple alignment."
            )

    # ---- HuggingFace dataset ----
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("datasets package not installed. Run: pip install datasets")

    logger.info("Loading HF dataset '%s' (split=%s) ...", cfg.hf_dataset, cfg.hf_split)
    hf_dataset = load_dataset(cfg.hf_dataset, split=cfg.hf_split)

    n_total = len(hf_dataset)
    n_target = n_total if cfg.max_samples < 0 else min(cfg.max_samples, n_total)
    logger.info("Will generate %d samples (dataset has %d rows).", n_target, n_total)

    # ---- Output directories ----
    audio_dir = cfg.output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cfg.output_dir / "dataset.jsonl"

    n_ok = 0
    n_interrupted = 0
    n_skip = 0

    with open(jsonl_path, "w") as jsonl_f:
        for idx in range(n_target):
            row = hf_dataset[idx]
            messages = extract_messages(row, cfg.hf_messages_field)

            if not messages:
                logger.warning("Sample %d: no messages found, skipping.", idx)
                n_skip += 1
                continue

            logger.info(
                "[%d/%d] Processing %d-turn conversation ...",
                idx + 1,
                n_target,
                len(messages),
            )

            try:
                main_audio, other_audio, alignments, duration = process_conversation(
                    messages, client, cfg, rng, w_model
                )
            except Exception as exc:
                logger.error("Sample %d failed: %s", idx, exc, exc_info=args.verbose)
                n_skip += 1
                continue

            if duration < 0.1 or not alignments:
                logger.warning("Sample %d: output too short or empty, skipping.", idx)
                n_skip += 1
                continue

            # ---- write WAV ----
            wav_path = audio_dir / f"sample_{idx:06d}.wav"
            write_stereo_wav(wav_path, main_audio, other_audio, cfg.sample_rate)

            # ---- write alignment JSON ----
            json_path = audio_dir / f"sample_{idx:06d}.json"
            with open(json_path, "w") as jf:
                json.dump({"alignments": alignments}, jf, ensure_ascii=False)

            # ---- write JSONL index entry ----
            entry = {"path": str(wav_path.resolve()), "duration": round(duration, 3)}
            jsonl_f.write(json.dumps(entry) + "\n")
            jsonl_f.flush()

            # Track interruption stats
            interrupted = any(
                a[2] == SPEAKER_MAIN and a[1][1] < duration - INTER_TURN_SILENCE_SEC
                for a in alignments[-5:]
                if a[2] == SPEAKER_OTHER
            )
            n_interrupted += int(interrupted)
            n_ok += 1

            logger.info(
                "  -> %s  duration=%.1fs  words=%d",
                wav_path.name,
                duration,
                len(alignments),
            )

    # ---- summary ----
    logger.info("=" * 60)
    logger.info("Generated %d samples  (%d skipped)", n_ok, n_skip)
    logger.info("JSONL index: %s", jsonl_path)
    logger.info(
        "Use in train config:  data.train_data: %s", jsonl_path
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
