"""Effective parameters, request validation, and generator command construction."""

from __future__ import annotations

import math
import os
import re
import secrets
from pathlib import Path

from . import constants as C
from .models import GenerateStep, GenParams, Job, JobRequest, MediaAsset, Project, ResolvedImage, ResolvedMedia
from .settings import Settings

_SECRET_ENV = re.compile(r"(OPENAI|API_KEY|_KEY$|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)


def is_lora_name(name: str) -> bool:
    """A plain ``*.safetensors`` file name; no directories or hidden files."""
    return (
        name == Path(name).name and "\\" not in name and not name.startswith(".")
        and name.endswith(C.LORA_SUFFIX) and len(name) > len(C.LORA_SUFFIX)
    )


def effective_params(project: Project, step: GenerateStep) -> GenParams:
    data = project.defaults.model_dump()
    data.update(step.overrides)
    return GenParams.model_validate(data)


def validate_params(params: GenParams, mode: str) -> list[str]:
    errors = []
    for name in ("width", "height"):
        value = getattr(params, name)
        if value % C.DIM_MULTIPLE or not C.MIN_DIM <= value <= C.MAX_DIM:
            errors.append(
                f"{name.title()} must be a multiple of {C.DIM_MULTIPLE} "
                f"between {C.MIN_DIM} and {C.MAX_DIM}."
            )
    if params.frames != C.snap_frames(params.frames) or params.frames < C.MIN_FRAMES:
        errors.append(
            f"Frames must be 17*n+5 between {C.MIN_FRAMES} and {C.MAX_FRAMES} "
            f"(nearest valid: {C.snap_frames(params.frames)})."
        )
    if not 1 <= params.steps <= C.MAX_STEPS:
        errors.append(f"Steps must be between 1 and {C.MAX_STEPS}.")
    for label, shift in (("Video shift", params.shift), ("Audio shift", params.audio_shift)):
        if shift is not None and not C.MIN_SHIFT <= shift <= C.MAX_SHIFT:
            errors.append(f"{label} must be between {C.MIN_SHIFT:g} and {C.MAX_SHIFT:g}.")
    if params.seed != "random" and not 0 <= params.seed <= C.SEED_MAX:
        errors.append(f"Seed must be between 0 and {C.SEED_MAX}, or random.")
    if params.strategy not in C.STRATEGIES:
        errors.append(f"Unknown strategy: {params.strategy}.")
    if params.strategy == "context_parallel" and not (
        C.MIN_CP_WORLD_SIZE <= params.cp_world_size <= C.MAX_CP_WORLD_SIZE
    ):
        errors.append(
            f"GPU count must be between {C.MIN_CP_WORLD_SIZE} and {C.MAX_CP_WORLD_SIZE}."
        )
    if mode == "ref2va" and params.reference_short_edge is not None and not (
        C.MIN_REFERENCE_SHORT_EDGE <= params.reference_short_edge <= C.MAX_REFERENCE_SHORT_EDGE
    ):
        errors.append(
            f"Reference short edge must be between {C.MIN_REFERENCE_SHORT_EDGE} "
            f"and {C.MAX_REFERENCE_SHORT_EDGE}."
        )
    if mode == "ref2va" and params.reference_video_short_edge is not None and not (
        C.MIN_REFERENCE_VIDEO_SHORT_EDGE <= params.reference_video_short_edge <= C.MAX_REFERENCE_SHORT_EDGE
    ):
        errors.append(
            f"Reference video short edge must be between {C.MIN_REFERENCE_VIDEO_SHORT_EDGE} "
            f"and {C.MAX_REFERENCE_SHORT_EDGE}."
        )
    if len(params.loras) > C.MAX_LORAS:
        errors.append(f"At most {C.MAX_LORAS} LoRAs are allowed.")
    names = [lora.name for lora in params.loras]
    if len(set(names)) != len(names):
        errors.append("Each LoRA can be used only once.")
    for lora in params.loras:
        if not is_lora_name(lora.name):
            errors.append(f"Invalid LoRA file name: {lora.name!r}.")
        if not C.MIN_LORA_SCALE <= lora.scale <= C.MAX_LORA_SCALE:
            errors.append(
                f"LoRA scale for {lora.name} must be between {C.MIN_LORA_SCALE} and {C.MAX_LORA_SCALE}."
            )
    return errors


def missing_loras(params: GenParams, lora_dir: Path) -> list[str]:
    return [
        f"LoRA not found in the library: {lora.name}."
        for lora in params.loras
        if is_lora_name(lora.name) and not (lora_dir / lora.name).is_file()
    ]


def selected_images(project: Project, step: GenerateStep) -> list[ResolvedImage]:
    """Enabled, bound slots in slot order; unselected pool images never appear."""
    resolved = []
    for binding in step.images:
        if binding.enabled and binding.asset_id:
            asset = project.asset(binding.asset_id)
            resolved.append(ResolvedImage(asset_id=asset.id, path=asset.path))
    return resolved


def reference_media(project: Project, step: GenerateStep) -> tuple[list[MediaAsset], list[MediaAsset]]:
    """The step's (videos, audio clips) in reference order; raises KeyError for a missing one."""
    return ([project.media_asset(i) for i in step.ref_videos],
            [project.media_asset(i) for i in step.ref_audios])


def media_labels(project: Project, step: GenerateStep) -> dict[tuple[str, str], str]:
    """Prompt labels per (kind, media ID); a video's soundtrack takes the next ``<Audio j>``."""
    labels, audio = {}, 0
    for k, media_id in enumerate(step.ref_videos, 1):
        label = f"<Video {k}>"
        try:
            if project.media_asset(media_id).has_audio:
                audio += 1
                label = f"<Audio {audio}> + {label}"
        except KeyError:
            pass
        labels[("video", media_id)] = label
    for media_id in step.ref_audios:
        audio += 1
        labels[("audio", media_id)] = f"<Audio {audio}>"
    return labels


def _clip_errors(clips: list[MediaAsset], noun: str) -> list[str]:
    if (noun == "video" and len(clips) == 1 and math.isfinite(clips[0].duration_s)
            and clips[0].duration_s > C.MAX_REFERENCE_CLIP_S):
        return []
    errors = []
    low = C.MIN_REFERENCE_CLIP_S - C.REFERENCE_CLIP_TOLERANCE_S
    high = C.MAX_REFERENCE_CLIP_S + C.REFERENCE_CLIP_TOLERANCE_S
    if len(clips) > C.REFERENCE_MEDIA_SLOTS:
        errors.append(f"At most {C.REFERENCE_MEDIA_SLOTS} reference {noun}s are allowed.")
    for clip in clips:
        if not low <= clip.duration_s <= high:
            errors.append(
                f"Reference {noun} '{clip.name}' is {clip.duration_s:.1f} s; each must be "
                f"{C.MIN_REFERENCE_CLIP_S:g}-{C.MAX_REFERENCE_CLIP_S:g} s."
            )
    total = sum(clip.duration_s for clip in clips)
    if total > high:
        errors.append(
            f"Reference {noun}s total {total:.1f} s; at most {C.MAX_REFERENCE_CLIP_S:g} s are allowed."
        )
    return errors


def validate_step(
    project: Project, step: GenerateStep, prompt_text: str, lora_dir: Path | None = None
) -> list[str]:
    errors = []
    if not prompt_text.strip():
        errors.append("The prompt is empty; save a prompt first.")
    if len(step.images) > C.IMAGE_SLOTS:
        errors.append(f"At most {C.IMAGE_SLOTS} image slots are allowed.")
    try:
        images = selected_images(project, step)
        videos, audios = reference_media(project, step)
    except KeyError as exc:
        return [*errors, str(exc)]
    if step.mode == "t2va" and images:
        errors.append("Text-only mode uses no images; disable the image slots.")
    if step.mode == "fl2va" and len(images) != 1:
        errors.append("First-frame mode needs exactly one enabled image.")
    if step.mode == "ref2va":
        if not images and not videos:
            errors.append(
                f"Reference mode needs 1 to {C.IMAGE_SLOTS} enabled images or a reference video "
                "(reference audio cannot be used on its own)."
            )
        errors += _clip_errors(videos, "video")
        errors += _clip_errors(audios, "audio clip")
    errors += validate_params(effective_params(project, step), step.mode)
    if lora_dir is not None:
        errors += missing_loras(effective_params(project, step), lora_dir)
    return errors


def build_request(project: Project, step: GenerateStep, prompt_text: str) -> JobRequest:
    """Freeze the request; a random seed becomes a concrete, recorded value."""
    params = effective_params(project, step)
    if params.seed == "random":
        params = params.model_copy(update={"seed": secrets.randbelow(C.SEED_MAX + 1)})
    videos, audios = reference_media(project, step) if step.mode == "ref2va" else ([], [])
    return JobRequest(
        mode=step.mode,
        prompt_text=prompt_text,
        prompt_revision=step.prompt_revision,
        images=selected_images(project, step),
        videos=[ResolvedMedia(media_id=m.id, path=m.path) for m in videos],
        audios=[ResolvedMedia(media_id=m.id, path=m.path) for m in audios],
        params=params,
    )


def build_command(
    settings: Settings, job: Job, project_dir: Path, job_dir: Path, take_dir: Path
) -> list[str]:
    req = job.request
    p = req.params
    splitter = settings.repo_root / "generate_reference_video.py"
    cmd = [str(settings.generator_python), str(settings.generator_script)]
    if req.mode == "ref2va" and req.videos and settings.generator_script.resolve() != splitter.resolve():
        cmd = [str(settings.generator_python), str(splitter),
               "--generator-script", str(settings.generator_script)]
    cmd += [
        "--strategy", p.strategy,
        "--prompt-file", str(job_dir / "prompt.txt"),
        "--frames", str(p.frames),
        "--width", str(p.width),
        "--height", str(p.height),
        "--steps", str(p.steps),
        "--seed", str(p.seed),
        "--output-dir", str(take_dir),
        "--output", "clip.mp4",
        "--no-auto-download",
        "--run-id", job.id,
        "--progress-jsonl", str(job_dir / "progress.jsonl"),
    ]
    if req.mode == "fl2va":
        cmd += ["--image", str(project_dir / req.images[0].path)]
    elif req.mode == "ref2va":
        for image in req.images:
            cmd += ["--reference-image", str(project_dir / image.path)]
        for video in req.videos:
            cmd += ["--reference-video", str(project_dir / video.path)]
        for audio in req.audios:
            cmd += ["--reference-audio", str(project_dir / audio.path)]
        if p.reference_short_edge is not None:
            cmd += ["--reference-short-edge", str(p.reference_short_edge)]
        if req.videos and p.reference_video_short_edge is not None:
            cmd += ["--reference-video-short-edge", str(p.reference_video_short_edge)]
    for lora in p.loras:
        cmd += ["--lora", f"{settings.lora_path / lora.name}:{lora.scale}"]
    if p.shift is not None:
        cmd += ["--shift", str(p.shift)]
    if p.audio_shift is not None:
        cmd += ["--audio-shift", str(p.audio_shift)]
    return cmd


def build_env(settings: Settings, params: GenParams, master_port: int) -> dict[str, str]:
    """Generator environment without credentials or unrelated secrets."""
    env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
    env.pop("NICEGUI_STORAGE_PATH", None)
    env.update(
        HF_HOME=str(settings.hf_home),
        MASTER_PORT=str(master_port),
        PYTHONUNBUFFERED="1",
        LC_ALL="C.UTF-8",
        LANG="C.UTF-8",
    )
    if params.strategy == "context_parallel":
        env["CP_WORLD_SIZE"] = str(params.cp_world_size)
    else:
        env.pop("CP_WORLD_SIZE", None)
    return env
