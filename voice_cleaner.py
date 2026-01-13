import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from spleeter.separator import Separator


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def run_cmd(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False, check=False)


def ensure_success(result, title):
    if result.returncode == 0:
        return
    stderr_text = (result.stderr or b"").decode("utf-8", errors="replace")
    raise RuntimeError(f"{title} failed (code={result.returncode}):\n{stderr_text}")


def find_input_videos(input_path: Path):
    if input_path.is_file():
        return [input_path]

    videos = []
    for file_path in sorted(input_path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in VIDEO_EXTS:
            videos.append(file_path)
    return videos


def extract_audio_to_wav(video_path: Path, wav_path: Path, sample_rate=44100):
    result = run_cmd([
        "ffmpeg", "-v", "error", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "2",
        "-ar", str(sample_rate),
        "-f", "wav",
        str(wav_path)
    ])
    ensure_success(result, "ffmpeg extract wav")


def get_stem_file(stems_root: Path, stems_folder: str, stem_filename: str) -> Path:
    direct_path = stems_root / stems_folder / stem_filename
    if direct_path.exists():
        return direct_path

    matches = list(stems_root.rglob(stem_filename))
    if matches:
        return matches[0]

    raise RuntimeError(f"Stem not found: {stem_filename} under {stems_root}")


def parse_loudnorm_json(stderr_bytes: bytes):
    text = stderr_bytes.decode("utf-8", errors="replace")
    blocks = re.findall(r"\{[\s\S]*?\}", text)
    if not blocks:
        tail = text[-2000:] if len(text) > 2000 else text
        raise RuntimeError("===>  Could not find loudnorm JSON in ffmpeg output.\n--- stderr tail ---\n" + tail)
    return json.loads(blocks[-1])


def apply_loudnorm_2pass(input_wav: Path, output_wav: Path, target_i=-16.0, target_tp=-1.0, target_lra=11.0):
    filter_pass1 = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
    pass1 = run_cmd([
        "ffmpeg", "-hide_banner", "-nostats",
        "-loglevel", "info",
        "-i", str(input_wav),
        "-af", filter_pass1,
        "-f", "null", "-"
    ])
    ensure_success(pass1, "ffmpeg loudnorm pass1")
    loudnorm_data = parse_loudnorm_json(pass1.stderr or b"")

    measured_i = float(loudnorm_data["input_i"])
    measured_tp = float(loudnorm_data["input_tp"])
    measured_lra = float(loudnorm_data["input_lra"])
    measured_thresh = float(loudnorm_data["input_thresh"])
    offset = float(loudnorm_data["target_offset"])

    speech_chain = (
        "highpass=f=80,"
        "lowpass=f=12000,"
        "equalizer=f=200:t=q:w=1.0:g=-3,"
        "equalizer=f=2500:t=q:w=1.0:g=4,"
        "acompressor=threshold=-24dB:ratio=4:attack=5:release=140"
    )

    loudnorm_pass2 = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={measured_i}:measured_TP={measured_tp}:measured_LRA={measured_lra}:"
        f"measured_thresh={measured_thresh}:offset={offset}:linear=true:print_format=summary"
    )

    filter_pass2 = f"{speech_chain},{loudnorm_pass2},alimiter=limit=0.891"

    pass2 = run_cmd([
        "ffmpeg", "-v", "error", "-y",
        "-i", str(input_wav),
        "-af", filter_pass2,
        str(output_wav)
    ])
    ensure_success(pass2, "ffmpeg loudnorm pass2")


def build_speech_frame_mask(audio_mono: np.ndarray, sample_rate: int,
                            frame_ms=20.0, hop_ms=10.0, pad_ms=150.0, hysteresis_db=3.0):
    frame_size = max(int(round(sample_rate * frame_ms / 1000.0)), 64)
    hop_size = max(int(round(sample_rate * hop_ms / 1000.0)), 16)

    if len(audio_mono) < frame_size:
        audio_mono = np.pad(audio_mono, (0, frame_size - len(audio_mono)))

    frames_count = 1 + (len(audio_mono) - frame_size) // hop_size
    window = np.hanning(frame_size).astype(np.float32)

    frame_rms = np.empty(frames_count, dtype=np.float32)
    for frame_index in range(frames_count):
        start = frame_index * hop_size
        frame = audio_mono[start:start + frame_size] * window
        frame_rms[frame_index] = np.sqrt(np.mean(frame * frame) + 1e-12)

    rms_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    noise_floor_db = np.percentile(rms_db, 20.0)
    speech_peak_db = np.percentile(rms_db, 95.0)
    dynamic_range_db = speech_peak_db - noise_floor_db

    if dynamic_range_db < 6.0:
        return np.ones(frames_count, dtype=bool), hop_size

    turn_on_db = noise_floor_db + 0.35 * dynamic_range_db
    turn_off_db = turn_on_db - hysteresis_db

    speech_frames = np.zeros(frames_count, dtype=bool)
    in_speech = False
    for i, val_db in enumerate(rms_db):
        if (not in_speech) and val_db >= turn_on_db:
            in_speech = True
        elif in_speech and val_db <= turn_off_db:
            in_speech = False
        speech_frames[i] = in_speech

    pad_frames = int(round(pad_ms / hop_ms))
    if pad_frames > 0:
        kernel = np.ones(2 * pad_frames + 1, dtype=np.int32)
        speech_frames = np.convolve(speech_frames.astype(np.int32), kernel, mode="same") > 0

    return speech_frames, hop_size


def frames_mask_to_envelope(speech_frames: np.ndarray, hop_samples: int, total_samples: int,
                            sample_rate: int, fade_ms=30.0):
    envelope = np.repeat(speech_frames.astype(np.float32), hop_samples)

    if envelope.size < total_samples:
        envelope = np.pad(envelope, (0, total_samples - envelope.size), mode="edge")
    else:
        envelope = envelope[:total_samples]

    fade_samples = max(int(round(sample_rate * fade_ms / 1000.0)), 1)
    smooth_kernel = np.ones(fade_samples, dtype=np.float32) / float(fade_samples)
    envelope = np.convolve(envelope, smooth_kernel, mode="same")

    return np.clip(envelope, 0.0, 1.0)


def process_video(video_path: Path, output_video_path: Path, spleeter: Separator,
                  gate_db: float, bleed: float):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)

        extracted_wav = tmp_dir / "input.wav"
        stems_output_dir = tmp_dir / "stems"
        stems_output_dir.mkdir(parents=True, exist_ok=True)

        extract_audio_to_wav(video_path, extracted_wav, sample_rate=44100)

        spleeter.separate_to_file(str(extracted_wav), str(stems_output_dir), codec="wav", synchronous=True)

        stems_folder = extracted_wav.stem
        vocals_path = get_stem_file(stems_output_dir, stems_folder, "vocals.wav")
        accompaniment_path = get_stem_file(stems_output_dir, stems_folder, "accompaniment.wav")

        vocals_stereo, sample_rate = sf.read(vocals_path, dtype="float32", always_2d=True)
        accompaniment_stereo, _ = sf.read(accompaniment_path, dtype="float32", always_2d=True)

        vocals = np.mean(vocals_stereo, axis=1)
        accompaniment = np.mean(accompaniment_stereo, axis=1)

        length = min(len(vocals), len(accompaniment))
        vocals = vocals[:length]
        accompaniment = accompaniment[:length]

        if bleed > 0.0:
            vocals = vocals - float(bleed) * accompaniment

        speech_frames, hop_samples = build_speech_frame_mask(vocals, sample_rate)
        speech_envelope = frames_mask_to_envelope(
            speech_frames, hop_samples,
            total_samples=len(vocals),
            sample_rate=sample_rate,
            fade_ms=30.0
        )

        silence_gain = 10.0 ** (gate_db / 20.0)  # e.g. -75 dB
        gain_curve = silence_gain + (1.0 - silence_gain) * speech_envelope
        cleaned_vocals = np.clip(vocals * gain_curve, -1.0, 1.0)

        mid_wav = tmp_dir / "mid.wav"
        final_wav = tmp_dir / "final.wav"

        sf.write(mid_wav, cleaned_vocals, sample_rate, subtype="PCM_16")
        apply_loudnorm_2pass(mid_wav, final_wav, target_i=-16.0, target_tp=-1.0, target_lra=11.0)

        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        mux = run_cmd([
            "ffmpeg", "-v", "error", "-y",
            "-i", str(video_path),
            "-i", str(final_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_video_path)
        ])
        ensure_success(mux, "ffmpeg mux")


def main():
    parser = argparse.ArgumentParser("Voice Cleaner")
    parser.add_argument("--in", dest="input_path", required=True, help="Input file or folder (fixtures)")
    parser.add_argument("--out", dest="output_dir", required=True, help="Output folder (out)")

    parser.add_argument("--model", default="spleeter:2stems", help="spleeter:2stems / 4stems / 5stems")
    parser.add_argument("--gate-db", type=float, default=-75.0, help="How silent between words: -60..-80")
    parser.add_argument("--bleed", type=float, default=0.15, help="Subtract accompaniment a bit (0..0.3)")

    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = find_input_videos(input_path)
    if not videos:
        raise SystemExit(f"===> ERROR No video files found in: {input_path}")

    spleeter = Separator(args.model)

    for video in videos:
        output_video = output_dir / f"{video.stem}_clean{video.suffix}"
        print(f"===> {video.name} -> {output_video.name}")
        process_video(video, output_video, spleeter, gate_db=args.gate_db, bleed=args.bleed)

    print("===> Done")


if __name__ == "__main__":
    main()
