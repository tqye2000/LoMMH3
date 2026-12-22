from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import av

from join_videos_with_audio import join_videos


FPS = 24
MIN_FRAMES = 124
MAX_FRAMES = 345
REFERENCE_LIMIT_SECONDS = 15


@dataclass(frozen=True)
class VideoSection:
    start_frame: int
    frames: int
    generation_frames: int


def plan_sections(duration: float) -> list[VideoSection]:
    """Cover the source at 24 fps, avoiding a final section below model minimum."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Reference video duration must be finite and positive.")
    total_frames = math.ceil(duration * FPS)
    full_sections, remainder = divmod(total_frames, MAX_FRAMES)
    lengths = [MAX_FRAMES] * full_sections
    if remainder:
        if lengths and remainder < MIN_FRAMES:
            lengths[-1] -= MIN_FRAMES - remainder
            remainder = MIN_FRAMES
        lengths.append(remainder)
    sections = []
    start_frame = 0
    for frames in lengths:
        generation_frames = min(MAX_FRAMES, max(MIN_FRAMES, 17 * math.ceil((frames - 5) / 17) + 5))
        sections.append(VideoSection(start_frame, frames, generation_frames))
        start_frame += frames
    return sections


def video_duration(path: Path) -> float:
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        video = container.streams.video[0]
        if video.duration is not None and video.time_base is not None:
            duration = float(video.duration * video.time_base)
        elif video.frames and video.average_rate:
            duration = float(video.frames / video.average_rate)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            raise ValueError(f"Cannot determine reference video duration: {path}")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration in {path}: {duration}")
    return duration


def ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError(
            "Long reference videos need FFmpeg. Install it or run: "
            f"{sys.executable} -m pip install imageio-ffmpeg"
        ) from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def cut_video(executable: str, source: Path, output: Path, start: float, frames: int) -> None:
    subprocess.run(
        [
            executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{start:.9f}", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", f"fps={FPS},tpad=stop_mode=clone:stop_duration=1,scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-af", "apad", "-t", f"{frames / FPS:.9f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def _progress(progress_file: Path | None, event: str, **fields) -> None:
    if progress_file is not None:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        with progress_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": time.time(), "event": event, **fields}) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    started = time.perf_counter()
    arguments = list(sys.argv[1:] if argv is None else argv)
    backend_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    backend_parser.add_argument(
        "--generator-script", type=Path, default=Path(__file__).with_name("LoMMH.py"),
        help="Single-section generator script (defaults to LoMMH.py).",
    )
    parser = argparse.ArgumentParser(
        description="Generate from a reference video, automatically splitting inputs over 15 s. "
        "Other options are forwarded to LoMMH.py. In split mode, --frames is set per section.",
        allow_abbrev=False,
        parents=[backend_parser],
    )
    parser.add_argument("--reference-video", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output", default="minimax_h3_ref2va.mp4")
    parser.add_argument("--frames", type=int, default=MAX_FRAMES)
    parser.add_argument("--run-id")
    parser.add_argument("--progress-jsonl", type=Path)
    args, generation_args = parser.parse_known_args(arguments)
    generator = [sys.executable, str(args.generator_script)]
    durations = [video_duration(path) for path in args.reference_video]
    if all(duration <= REFERENCE_LIMIT_SECONDS for duration in durations):
        _, forwarded = backend_parser.parse_known_args(arguments)
        subprocess.run([*generator, *forwarded], check=True)
        return 0
    if len(args.reference_video) != 1:
        parser.error("Automatic splitting requires exactly one --reference-video.")

    executable = ffmpeg_executable()
    source = args.reference_video[0].resolve()
    filename = args.output if args.output.lower().endswith(".mp4") else args.output + ".mp4"
    output = (args.output_dir / filename).resolve()
    if output == source:
        parser.error("Output must not overwrite the reference video.")
    sections = plan_sections(durations[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = Path(tempfile.mkdtemp(prefix=f"{output.stem}_parts_", dir=output.parent))
    print(
        f"[ref2va] Splitting {durations[0]:.3f}s into {len(sections)} sections "
        f"of at most {MAX_FRAMES / FPS:.3f}s. Per-section frames override --frames.",
        flush=True,
    )
    print(f"[ref2va] References, generated clips and run logs: {parts_dir}", flush=True)
    manifest = {
        "mode": "ref2va", "run_id": args.run_id,
        "source": str(source), "source_duration_seconds": durations[0],
        "fps": FPS, "arguments": arguments, "sections": [],
    }
    clips = []
    last_log = {}
    for index, section in enumerate(sections, start=1):
        prefix = f"section_{index:04d}"
        reference = parts_dir / f"{prefix}_reference.mp4"
        generated = parts_dir / f"{prefix}_generated.mp4"
        trimmed = parts_dir / f"{prefix}.mp4"
        _progress(args.progress_jsonl, "stage", name=f"preparing section {index}/{len(sections)}")
        print(f"[ref2va] Section {index}/{len(sections)}: generating {section.generation_frames} frames", flush=True)
        cut_video(executable, source, reference, section.start_frame / FPS, section.frames)
        _progress(args.progress_jsonl, "stage", name=f"generating section {index}/{len(sections)}")
        tracking_args = []
        if args.run_id is not None:
            tracking_args += ["--run-id", args.run_id]
        if args.progress_jsonl is not None:
            tracking_args += ["--progress-jsonl", str(parts_dir / f"{prefix}_progress.jsonl")]
        subprocess.run(
            [
                *generator, *generation_args, *tracking_args, "--reference-video", str(reference),
                "--frames", str(section.generation_frames),
                "--output-dir", str(parts_dir), "--output", generated.name,
            ],
            check=True,
        )
        if video_duration(generated) + 1 / FPS < section.frames / FPS:
            raise ValueError(f"Generated section is shorter than requested: {generated}")
        if section.frames == section.generation_frames:
            clip = generated
        else:
            cut_video(executable, generated, trimmed, 0, section.frames)
            clip = trimmed
        clips.append(clip)
        last_log = json.loads(generated.with_suffix(".json").read_text(encoding="utf-8"))
        manifest["sections"].append({
            **asdict(section), "reference": str(reference), "generated": str(generated),
            "clip": str(clip), "run_log": str(generated.with_suffix(".json")),
        })
        (parts_dir / "sections.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[ref2va] Joining {len(clips)} generated sections with audio", flush=True)
    _progress(args.progress_jsonl, "stage", name="joining")
    result = join_videos(clips, output)
    manifest["output"] = str(result.output)
    manifest["duration_seconds"] = result.duration_s
    manifest["parameters"] = {
        **last_log.get("parameters", {}),
        "reference_videos": [str(source)], "requested_frames": args.frames,
        "frames": result.video_frames, "fps": FPS, "duration_seconds": result.duration_s,
        "output_dir": str(output.parent), "output_filename": output.name, "output_path": str(output),
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _progress(args.progress_jsonl, "saved", path=str(output), log=str(output.with_suffix(".json")))
    _progress(args.progress_jsonl, "done", minutes=round((time.perf_counter() - started) / 60, 2))
    print(f"[ref2va] Saved {result.output} ({result.duration_s:.3f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())