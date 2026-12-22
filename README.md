# Q-Movie - A Simple AI Movie Maker

This project runs the MiniMax-H3 video-and-audio model from the local Hugging Face cache. It uses the Diffusers modular pipeline and supports text-to-video, first-frame image-to-video, and reference-media generation from images or motion videos.

Generation is offline after the required model files are present. The script rewrites the modular model index so components load from the cached snapshot instead of contacting the Hub.

## Features

- Text-to-video (`t2va`)
- First-frame image-to-video (`fl2va`) with `--image`
- Subject/style reference-image generation (`ref2va`) with one or more `--reference-image` arguments
- Motion/camera reference-video generation (`ref2va`) with one or more `--reference-video` arguments
- Video editing (`ref2va`): text-driven changes to an existing clip, such as a new hairstyle, while keeping its people, framing and soundtrack (see [Video editing](#video-editing-with-ref2va))
- Int8 quantisation and CPU/group offloading for smaller GPUs
- Optional LoRA adapters (`--lora PATH[:SCALE]`, stackable) on every strategy, including the int8 ones
- Few-step turbo LoRAs via adjustable flow shifts (`--shift`, `--audio-shift`; see [Turbo LoRAs](#turbo-few-step-loras))
- Explicit multi-GPU placement for the `max_gpu` strategy (needs ~64 GB/GPU; see note below)
- Context-parallel single-clip acceleration across GPUs with the `context_parallel` strategy (requires WSL2 or Linux — needs NCCL, which the Windows PyTorch wheels don't include)
- MP4 output with the model-generated audio track, plus a JSON run log per clip
- UTF-8 prompt files for prompts containing Chinese or other non-ASCII text
- Machine-readable progress events (`--progress-jsonl`) for front ends
- Joining clips end-to-end with synchronized audio (`join_videos_with_audio.py`)
- **MiniMax Studio**, a local web UI for multi-step projects, reference-image pools, a shared LoRA library, a durable generation queue, takes, last-frame chaining, and video export

## Files

- `LoMMH.py` — main command-line generation script
- `ui/` — MiniMax Studio web app (see [MiniMax Studio](#minimax-studio-web-ui))
- `start_ui.ps1` — starts MiniMax Studio in WSL2 from Windows (`-Port`, `-Distro`)
- `download_transformer_ref.py` — resumable downloader for the `ref2va` transformer partition
- `save_video_frames.py` — saves the first and last frames of a video as PNG images
- `join_videos_with_audio.py` — joins two or more videos into one MP4, keeping audio in sync
- `tools/sam3d/sam3d_body.py` — SAM 3D Body image/video inference and checkpoint download CLI
- `tools/sam3d/run_sam3d.ps1` — Windows runner (launch from the repository root with `.\tools\sam3d\run_sam3d.ps1`)
- `tools/sam3d/install_sam3d_wsl.sh` — installs SAM 3D inference dependencies in the WSL GPU environment
- `experiments/test_minimax-h3_v0.py` — early standalone pipeline test with hard-coded settings
- `experiments/make_mask.py` — legacy LTX mask-generation experiment
- `wsl_setup.sh` — one-time creation of the WSL2 GPU venv (`~/minimax-venv`, Linux `torch` with NCCL)
- `stage_cache_wsl.sh` — copies the model cache onto WSL2 ext4 (`~/hf_models`) for faster loading
- Windows launchers: `run_local.ps1`, `run_local_2.ps1`, `run_local_ref.ps1`, `run_local_cp.ps1`, `run_t2va.ps1`, `run_fl2va.ps1`
- WSL2/Linux launchers: `run_local.sh`, `run_local_cp.sh`, `run_t2va.sh`, `run_fl2va.sh`, `run_ref2va.sh`, `run_ref2va_cp.sh` (context parallel), `run_ref2va_offload.sh` (single-GPU `auto_offload` for conditioner OOMs), `run_ref2va_video.sh` (reference video + reference image, e.g. video editing)
- `prompts/`, `project_*/` — example UTF-8 prompts, reference images, and run logs
- `docs/` — prompt notes, reference-image plan, and the UI implementation plan
- `outputs/` — generated MP4 files and run logs

The shell launchers honour `MINIMAX_VENV` (default `~/minimax-venv`), `HF_HOME` (default `~/hf_models` if staged, else `/mnt/d/hf_models`), and `CP_WORLD_SIZE` (default 4). Extra arguments are forwarded to `LoMMH.py`.

## Requirements

Use the virtual environment in this workspace. Diffusers from the main branch is required for the MiniMax-H3 modular pipeline:

```powershell
& '.venv\Scripts\python.exe' -m pip install -U git+https://github.com/huggingface/diffusers.git
& '.venv\Scripts\python.exe' -m pip install -U transformers accelerate torchao av pillow peft
```

The environment must also have a compatible CUDA-enabled PyTorch installation for GPU generation. `peft` is only needed for `--lora`.

## Model cache

The scripts currently use this Hugging Face cache root and model cache:

```text
D:\hf_models
D:\hf_models\hub\models--MiniMaxAI--MiniMax-H3
```

`LoMMH.py` reads the active revision from `refs\main` and loads the matching snapshot from:

```text
D:\hf_models\hub\models--MiniMaxAI--MiniMax-H3\snapshots\<revision>
```

The base snapshot must contain `modular_model_index.json`, `transformer`, `text_encoder`, and the VAE components.

## Reference media and `ref2va`

Reference-media generation is selected by passing `--reference-image` and/or `--reference-video`. Up to 9 image references and up to 3 video references can be supplied; the options can be repeated. The order is preserved, so prompts should describe their roles as `<Picture 1>`, `<Picture 2>`, `<Video 1>`, and so on. Images are labelled first, then videos; a reference video with sound also gets an `<Audio N>` label for its soundtrack.

Example with a still subject reference and a motion reference video:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py `
  --strategy auto_offload `
  --reference-image images\subject.jpg `
  --reference-video videos\motion_reference.mp4 `
  --prompt-file prompts\prompt2.txt `
  --frames 345 `
  --width 704 `
  --height 384 `
  --steps 35 `
  --seed 52 `
  --output hl_output_ref_video.mp4
```

Example with two image references:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py `
  --strategy auto_offload `
  --reference-image images\img_1.jpg `
  --reference-image images\img_2.jpg `
  --prompt-file prompts\prompt2.txt `
  --frames 345 `
  --width 704 `
  --height 384 `
  --steps 35 `
  --seed 52 `
  --output output2.mp4
```

`--reference-image`, `--reference-video`, and `--image` are different modes and cannot be combined. Reference-media generation is supported by `auto_offload`, `bf16_single`, `max_gpu`, and `context_parallel`; it is not supported by the experimental `multi_gpu` layout.

### Reference image memory and `--reference-short-edge`

Every reference image is resized so its **short edge is 2048 px** (the released model's own convention) before it is turned into Qwen3-VL vision tokens and VAE condition latents — independent of `--width`/`--height`. This resize is aspect-ratio driven with no maximum-pixels cap, so a wide or tall reference (e.g. the last frame of a previous clip, chained in for continuity) costs noticeably more than a near-square one: at a fixed 2048 px short edge, a 16:9 frame encodes to roughly 1.4x the tokens of a 3:4 portrait, and a 2.39:1 frame roughly 1.8x.

This is a common cause of an out-of-memory error that happens early, during "Encoding prompt on each rank" (the Qwen3-VL conditioner), rather than during denoising — reducing `--width`/`--height` does not help that stage, because it runs before the generated canvas is touched, and under `context_parallel` the conditioner is not sharded across GPUs (only the denoise step is).

Use `--reference-short-edge PX` (64–4096) to override the 2048 px default for all reference images in the request:

| `--reference-short-edge` | Last frame encoded | Relative reference cost |
| --- | --- | --- |
| 2048 (default) | 2048×3744 | 1.0× |
| 1536 | 1536×2816 | ~0.56× |
| 1280 | 1280×2336 | ~0.39× |
| 1024 | 1024×1888 | ~0.25× |

```powershell
& '.venv\Scripts\python.exe' LoMMH.py `
  --strategy context_parallel `
  --reference-image project_3\outputs\part1_last.jpg `
  --reference-image project_3\female_role_s.jpg `
  --prompt-file project_3\prompt_2.txt `
  --frames 345 --width 704 --height 384 --steps 35 --seed 22 `
  --reference-short-edge 1280 `
  --output part2.mp4
```

Cost scales roughly with the square of the short edge, so `1280` costs about 0.39x of the 2048 default and `1024` about 0.25x. Lower it in steps (e.g. 1536 -> 1280 -> 1024) until the conditioner stage fits; this keeps the full, uncropped reference image (useful for last-frame continuity chaining) rather than cropping it, at some cost to reference fidelity. If lowering it is not enough, switch `--strategy` to `auto_offload`, which streams the conditioner's weights instead of holding them fully resident and tends to resolve conditioner-stage OOMs that `context_parallel` cannot, since `context_parallel` only shards the denoise step.

### Additional `ref2va` weights

The base MiniMax-H3 snapshot does not include the separate `transformer_ref` partition required by `ref2va`. When reference images are requested, `LoMMH.py` checks for that partition before loading the pipeline. If it is missing or incomplete, it automatically launches the resumable downloader, temporarily enables Hub access, verifies the downloaded shards, and then resumes generation in offline mode.

The partition is approximately 61.7 GiB, so at least 65 GiB of free disk space is recommended. To download it manually:

```powershell
& '.venv\Scripts\python.exe' download_transformer_ref.py
```

Check the local partition without downloading:

```powershell
& '.venv\Scripts\python.exe' download_transformer_ref.py --check
```

Interrupted downloads can be resumed by running the same command again. If the Hub requests authentication, authenticate with Hugging Face before starting the download.

### Video editing with `ref2va`

A reference video can be the *source* of an edit rather than only a motion or camera reference: for example, keep a clip's scene, camera, cuts, actors and soundtrack, but change a character's hairstyle or clothing. The model card lists video editing as a `ref2va` task, but results depend heavily on the prompt.

> **Face replacement does not work locally.** Every attempt to replace a person in the source video with the face from a reference image failed. The output either copied the source or applied only the text changes (e.g. short hair) and kept the original face. To put a specific person into a scene, generate it from scratch with reference images instead.

**Write the prompt in the official structured format.** With free-form prompts, the output simply reproduced the source video. MiniMax-H3 is trained on prompts produced by its (hosted, not open-sourced) H3-Context-IR rewriter, whose format is documented in the [full-reference prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md). Write the sections in English, in this order:

| Section | Content for an edit |
| --- | --- |
| `subject_definitions:` | One line per label. `<Subject 1>` is the person in `<Picture 1>` (describe face and hair); other `<Subject N>` for people kept from the video; `<Video 1> is the source video for the target video edit.`; `<Audio 1> is the synchronized audio track of <Video 1> and is reused in the target video.` |
| `summary:` | Starts with the task type, e.g. `[video editing + reference generation + audio reuse]`, then `The target video is an edited version of <Video 1>.` and what changes. |
| `retention_analysis:` | One line per label with `fully_preserved`, `partially_preserved`, `attribute_transfer` or `weak_reference` (audio: `fully_copy`, `partially_copy`, `reference`). |
| `detailed_description:` | A one-sentence style opening, then `[Shot 1] ...`, `[Shot 2] At 00:04.500, ...` in playback order, using the labels at each appearance. Speakers get stable IDs, e.g. `<Subject 1> (S1)`, and dialogue is written as `<d>[Chinese] ...</d>` in its original language. |
| `overall_soundscape:` | Ambience and physical sounds, e.g. copied from `<Audio 1>`. |
| `non_diegetic_music:` | Background score, or `N/A`. |

See [project_4/prompt_video_v4_edit.txt](project_4/prompt_video_v4_edit.txt) for a complete example. It changed the woman's hair as described, but did not take her face from the reference image. [docs/how-to-video-editing.md](docs/how-to-video-editing.md) has more recipes (look changes, person to animal, extending a clip, scene changes). Tips:

- Match the `[Shot N] At MM:SS.mmm` cut times, shot framing and dialogue to the actual source clip. Wrong shot descriptions make the model fall back to copying the source.
- Describe each change in text in every shot it applies to, naming the old and the new state.
- To change a voice, do not mark `<Audio 1>` as `fully_copy`; reference it instead, or add a voice sample with its own `<Audio N>` label.

Run it with [run_ref2va_video.sh](run_ref2va_video.sh) (context parallel under WSL2). Inputs can be overridden with environment variables:

```powershell
wsl -d Ubuntu -- bash -lc 'REF_VIDEO=/mnt/d/TQYE/Experiments/MiniMax/project_3/outputs/part1.mp4 REF_IMAGE=/mnt/d/TQYE/Experiments/MiniMax/images/cl.jpg PROMPTFILE=/mnt/d/TQYE/Experiments/MiniMax/project_4/prompt_video_v4_edit.txt OUTPUT=part1_edit.mp4 bash /mnt/d/TQYE/Experiments/MiniMax/run_ref2va_video.sh'
```

The equivalent direct call is:

```bash
~/minimax-venv/bin/python generate_reference_video.py --strategy context_parallel \
  --reference-image images/cl.jpg \
  --reference-video project_3/outputs/part1.mp4 \
  --prompt-file project_4/prompt_video_v4_edit.txt \
  --frames 345 --width 704 --height 384 --steps 35 --seed 22 \
  --reference-video-short-edge 384 \
  --output-dir project_4/outputs --output part1_edit.mp4
```

Notes:

- **Long videos:** the launcher uses [generate_reference_video.py](generate_reference_video.py) to automatically split a single reference video longer than 15 s, run generation once per section, then join the generated video and audio at the requested output path. Sections are at most 345 frames at 24 fps (14.375 s, the model's closest supported maximum to 14.5 s). A final remainder shorter than the model's minimum is redistributed across the last two sections. Generated padding is trimmed before joining; final duration matches the source to within one 24 fps frame.
- In split mode, `--frames` is overridden per section. The same prompt, images, seed, LoRAs and other options are reused for every section. Generation is sequential and reloads the model each time; visual or audio continuity across boundaries is not guaranteed. Prompts with absolute shot timestamps are not automatically rewritten for each section.
- Source sections, generated clips and individual run logs remain in a unique `<output-stem>_parts_*` folder beside the output, including after a failure. The joined output's JSON records the section boundaries and paths. No partial joined video replaces an existing output if generation fails.
- Splitting needs FFmpeg on `PATH` or the portable `imageio-ffmpeg` Python package (included in the root requirements). To install it in WSL: `~/minimax-venv/bin/python -m pip install imageio-ffmpeg`.
- Videos of 15 s or less use the original single-generation path. Keep `--frames` at the source clip's length; the reference video is truncated to the generated frame count. Valid reference clips are 2–15 s. Calling `LoMMH.py` directly does not enable automatic splitting; multiple simultaneous video references are not supported in split mode.
- **MiniMax Studio:** a single reference video over 15 s is accepted and split automatically. The queue reports the current section and joining stage, then records the joined result as one take with its full duration. Intermediate section progress stays in the parts folder. Cancelling stops the wrapper and its generator processes. Standalone audio and multiple-video duration limits still apply. Restart an already-running UI after updating; auto-reload is disabled.
- **Reference video memory:** each reference video is resized to a 768 px short edge by default, independent of `--width`/`--height`, and every frame is encoded. A 704×384 clip is upscaled to 1376×736, which can run out of memory in the conditioner on 48 GB cards. `--reference-video-short-edge 384` keeps such a clip at its native size; raise it if memory allows, since a smaller source gives the model less detail to edit.
- The source clip's soundtrack is always passed to the model when present.

## LoRA adapters

`--lora PATH[:SCALE]` loads a local LoRA (a `.safetensors` file or a folder) into the denoising transformer at `SCALE` (default `1.0`). Repeat the option to stack adapters, each with its own scale. It works with every strategy; adapters are loaded before group offloading or context parallelism is applied. Requires `peft` in the GPU venv (`wsl_setup.sh` installs it).

```bash
~/minimax-venv/bin/python LoMMH.py \
  --strategy context_parallel \
  --prompt-file project_3/prompt_1.txt \
  --lora /mnt/d/hf_models/loras/h3-realism-people-t2v-i2v-r2v.safetensors:0.8 \
  --output styled.mp4
```

Windows paths such as `D:\loras\style.safetensors:0.7` are parsed correctly; only a numeric suffix after the last `:` is taken as the scale.

### Example LoRAs

Two LoRAs are downloaded to `D:\hf_models\loras` (`/mnt/d/hf_models/loras` in WSL) and copied into the MiniMax Studio library (`~/minimax-ui-data/loras`). Both target the full (unpruned) transformer and have been checked to load into it.

| File | Source | Trigger word | Scale | Use |
| --- | --- | --- | --- | --- |
| `h3-realism-people-t2v-i2v-r2v.safetensors` (0.12 GB) | [fal/MiniMax-H3-Realism-People-LoRA](https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA) | `r34l1sm` | 1.0 (0.6–0.8 lighter) | Realistic people: skin texture, faces, film lighting. t2va, fl2va, ref2va. |
| `wushu_action_v7_fl2va_aitoolkit_adaln_full-int8convrot_bf16te_2000step.safetensors` (0.56 GB) | [Jojocodex/wushu-action-v7-minimax-h3-fl2va-ref2va-lora](https://huggingface.co/Jojocodex/wushu-action-v7-minimax-h3-fl2va-ref2va-lora) | `wushu_action` | 0.8–1.0 (0.6–0.8 if limbs or weapons break) | Martial-arts motion. Name specific moves (e.g. 扫堂腿, 腾空侧踹) and keep 1–2 moves per shot. Trained on single fighters, so duels are less stable. |

Start the prompt with the trigger word, for example `r34l1sm, a young woman faces the camera ...`. Check each model card for its license terms (the realism LoRA follows the MiniMax-H3 community license).

Stay close to the LoRA's training setup. Check its model card and the `ss_datasets` entry in the file's metadata. The wushu LoRA was trained on 832×480 clips of 39–124 frames (1.6–5 s). With it, a 345-frame, 1056×576 single shot at scale 1.0 fell apart: the cat changed shape, the clip cut away by itself, and frames blurred. The same prompt at 832×480, 124 frames and scale 0.8 stayed coherent. For longer scenes, generate several short steps and chain them with **Use in next step**.

Download more with the Windows venv (WSL's TLS setup rejects the Hub certificate), then copy into the UI library or upload them in the LoRAs tab:

```powershell
& '.venv\Scripts\python.exe' -c "from huggingface_hub import hf_hub_download as d; print(d('fal/MiniMax-H3-Realism-People-LoRA', 'h3-realism-people-t2v-i2v-r2v.safetensors', local_dir=r'D:\hf_models\loras'))"
wsl -d Ubuntu -- bash -lc 'cp /mnt/d/hf_models/loras/*.safetensors ~/minimax-ui-data/loras/'
```

Avoid LoRAs trained on a pruned checkpoint.

### Turbo (few-step) LoRAs

Step-distillation LoRAs cut generation from ~30 to 4–8 model passes. MiniMax-H3 is guidance-distilled (no CFG, one forward pass per step), so no guidance setting is needed; set the step count and the flow shifts the LoRA was trained with.

| LoRA | Passes | Workflows | Shift (video / audio) |
| --- | --- | --- | --- |
| [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) (v1.2, 768p) | 8 | t2va, fl2va | see model card |
| [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) (`v4_step600_ema`) | 4–8 (6–8 best) | t2va, fl2va | see model card |
| [Pika-Labs/Pika-H3-Flex-Turbo-LoRA](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA) | 2 / 4 / 8 (per file) | `*_fl2va` files: t2va, fl2va; `*_ref2va` files: ref2va | 6 / 3 (FL2VA), 12 / 3 (Ref2VA) |

- **`--steps` counts sigma grid points including the final 0**, so `--steps N` runs N-1 transformer passes. A "4-step" LoRA needs `--steps 5`, an "8-step" one `--steps 9`.
- **`--shift S` / `--audio-shift S`** override the video (default 12.0) and audio (default 3.0) flow shifts. A higher shift spends more steps at high noise, where layout and motion are decided. A LoRA run at a shift it was not trained with tends to blur, smear or break.
- Keep the turbo LoRA at scale 1.0. Avoid stacking strong style/motion LoRAs on top, and expect weaker audio below about 6 passes.

```bash
~/minimax-venv/bin/python LoMMH.py \
  --strategy context_parallel \
  --prompt-file project_3/prompt_1.txt \
  --reference-image images/cl.jpg \
  --lora /mnt/d/hf_models/loras/pika_h3_flex_turbo_4step_ref2va.safetensors \
  --steps 5 --shift 12 --audio-shift 3 \
  --output turbo.mp4
```

Notes:

- Diffusers converts the common MiniMax-H3 LoRA layouts (Diffusers/PEFT dumps, DiffSynth-Studio, and original-checkpoint key names). LoRAs trained against a *pruned* checkpoint fail with a size mismatch.
- With the int8 strategies the adapter runs unfused on top of the quantised weights (PEFT's torchao LoRA layer); it cannot be merged into them. fp32 LoRA factors are cast to bf16 after loading.
- In `ref2va` the adapter goes into `transformer_ref`. Published LoRAs target `transformer`, so results in reference mode may differ from what the LoRA was trained for.
- The adapters and scales are recorded under `loras` in the JSON run log.

## Running the generator

From the workspace root:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py
```

The default run is a 345-frame text-to-video generation using `max_gpu`. A short smoke test is:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py --steps 2 --frames 124 --strategy auto_offload
```

First-frame image-to-video (`fl2va`) on a single GPU:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py `
  --strategy auto_offload `
  --image images\100_1246_1245017111_o.jpg `
  --frames 345 `
  --prompt "A fashionable lady walking on a street with a handbag followed by a dog" `
  --output sample2.mp4
```

For non-ASCII prompts, prefer a UTF-8 file. `--prompt-file` overrides `--prompt` and avoids PowerShell/native-process code-page conversion:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py `
  --strategy auto_offload `
  --prompt-file prompts\prompt1.txt `
  --output prompt1.mp4
```

The included local example can also be run with:

```powershell
.\run_local.ps1
```

Extra arguments are forwarded by `run_local.ps1` to `LoMMH.py`.

## MiniMax Studio (web UI)

A local NiceGUI app that runs inside WSL2, launches `LoMMH.py` with the GPU
venv, and is opened from a Windows browser. Design and roadmap:
[docs/video-project-ui-implementation-plan.md](docs/video-project-ui-implementation-plan.md).

One-time setup (creates `~/minimax-ui-venv`, separate from the GPU venv):

```powershell
wsl -d Ubuntu -- bash /mnt/d/TQYE/Experiments/MiniMax/ui/setup_ui.sh
```

Start the app, then open the printed `http://localhost:8080/login?token=...` link
(Ctrl+C stops it):

```powershell
.\start_ui.ps1                # or: .\start_ui.ps1 -Port 8090
wsl -d Ubuntu -- bash /mnt/d/TQYE/Experiments/MiniMax/ui/run_ui.sh   # equivalent
```

### Current features

- **Home page:** project list and creation, environment checks (GPU venv, model
  snapshot and `transformer_ref` partition, GPU memory), and the global job queue.
- **Projects and steps:** each project holds an ordered list of steps with
  project-wide default parameters. A step has a mode (`t2va`, `fl2va`, `ref2va`),
  a UTF-8 prompt, generation parameters (frames, size, steps, video/audio shift,
  seed, strategy, reference short edge, LoRAs), and validation before queueing.
  Leave the shift fields empty to keep the model defaults (12 / 3).
- **Image pool:** upload reference images to the project (validated and stored
  immutably with thumbnails), then pick them into a step's slots. `ref2va` steps
  have up to 4 ordered slots (the model allows 9); `fl2va` uses one first-frame slot.
- **LoRA library:** the LoRAs tab uploads `*.safetensors` LoRAs (up to 8 GB;
  rejected unless the file is a valid safetensors file containing LoRA weights)
  into a library shared by all projects. Files copied into the library folder
  directly appear after pressing refresh. Under Parameters (per step) or in
  Project defaults, **Add LoRA** picks up to 4 library LoRAs, each with a scale
  from -2 to 2; they are passed to `LoMMH.py` as `--lora`. Missing files,
  duplicates, and out-of-range scales are reported before queueing.
- **Takes:** every generation creates a take with video preview, first/last
  frames, and run log. Select, delete, or reuse a take's seed; add its first or
  last frame to the pool; or **Use in next step** to chain the last frame into
  the following step for continuity.
- **Queue:** generations run one at a time in submission order. Closing the
  browser does not stop them, and a restarted app reattaches to a still-running
  generation or marks it `interrupted`. **Stop after current** pauses the queue;
  a job's stop button cancels it (including all context-parallel GPU workers);
  failed or cancelled jobs can be retried. Live progress and per-job logs are shown.
- **Exports:** choose and order steps, then join their selected takes into one
  MP4 with synchronized audio (hard cuts; inputs must share resolution and frame
  rate). Exports can be previewed, downloaded, and deleted.
- **Activity:** each project keeps a `project.log.jsonl` activity log shown in
  the Activity tab.

Not yet implemented: the AI prompt assistant, reference-video inputs in the UI,
assembly normalization (letterboxing, frame-rate conversion), and drag-and-drop
step reordering.

### Configuration

Settings come from `<data-root>/settings.json`, overridden by environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MINIMAX_UI_DATA` | `~/minimax-ui-data` | Project data root |
| `MINIMAX_UI_LORA_DIR` | `<data-root>/loras` | LoRA library folder (`lora_dir` in `settings.json`) |
| `MINIMAX_UI_HOST` / `MINIMAX_UI_PORT` | `127.0.0.1` / `8080` | Bind address and port |
| `MINIMAX_UI_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Accepted `Host` headers |
| `MINIMAX_GEN_PYTHON` | `~/minimax-venv/bin/python` | GPU venv interpreter |
| `MINIMAX_GEN_SCRIPT` | `<repo>/LoMMH.py` | Generator script |
| `HF_HOME` | `~/hf_models` if staged, else `/mnt/d/hf_models` | Model cache root |
| `MINIMAX_UI_GPU_CHECK` / `MINIMAX_UI_MODEL_CHECK` | enabled | Set to `0` to skip the GPU or model preflight check |
| `OPENAI_API_KEY` | unset | Key for the prompt **AI Edit** button (`openai_api_key` in `settings.json`) |
| `MINIMAX_UI_OPENAI_MODEL` | `gpt-5` | Model for **AI Edit** (`openai_model` in `settings.json`) |

Example `settings.json` (keep it private, e.g. `chmod 600`):

```json
{"openai_api_key": "sk-...", "openai_model": "gpt-5"}
```

The login link changes on every start and the app binds to localhost only.
Secrets such as `OPENAI_API_KEY` are stripped from the generator's environment.

### Tests

Run the tests (no GPU needed; a fake generator stands in for `LoMMH.py`):

```powershell
wsl -d Ubuntu -- bash /mnt/d/TQYE/Experiments/MiniMax/ui/setup_ui.sh --dev
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/TQYE/Experiments/MiniMax/ui && ~/minimax-ui-venv/bin/python -m pytest -q'
```

## Saving the first and last video frames

Use `save_video_frames.py` with any video format supported by PyAV/FFmpeg:

```powershell
& '.venv\Scripts\python.exe' save_video_frames.py outputs\sample2.mp4
```

By default, the images are saved next to the video as
`sample2_first.png` and `sample2_last.png`. Existing images with those names
are replaced. To use another destination directory:

```powershell
& '.venv\Scripts\python.exe' save_video_frames.py outputs\sample2.mp4 `
  --output-dir images\sample2
```

The script decodes the complete video stream rather than relying on duration
metadata, ensuring the saved last image is the final decodable frame.

## Joining clips

`join_videos_with_audio.py` concatenates two or more videos in order into one
H.264/AAC MP4. Inputs must share resolution and frame rate; each clip's audio is
trimmed or padded with silence to its video length so later clips stay in sync,
and clips without audio contribute silence.

```powershell
& '.venv\Scripts\python.exe' join_videos_with_audio.py `
  project_3\outputs\part1.mp4 project_3\outputs\part2.mp4 project_3\outputs\joined.mp4
```

`--fps N` forces the output frame rate (default: the first input's rate).

## Command-line options

| Option | Default | Description |
| --- | --- | --- |
| `--prompt TEXT` | built-in fox prompt | Text prompt. |
| `--prompt-file PATH` | — | Read a UTF-8 prompt file; overrides `--prompt`. |
| `--image PATH` | — | First-frame image for `fl2va`. |
| `--reference-image PATH` | — | Reference image for `ref2va`; repeat up to 9 times. |
| `--reference-video PATH` | — | Motion/camera reference video for `ref2va`; repeat up to 3 times. The video's soundtrack is used as a reference audio track when present. |
| `--reference-audio PATH` | — | Voice/music reference for `ref2va` (audio file, or a video whose soundtrack is taken); repeat up to 3 times, 2–15 s each. Must be paired with at least one `--reference-image` or `--reference-video`; at most 12 references in total. Label it `<Audio N>` in the prompt. |
| `--reference-short-edge PX` | 2048 | Short edge (64–4096) reference images are resized to before encoding. |
| `--reference-video-short-edge PX` | 768 | Short edge (≥64) reference videos are resized to before encoding, independent of `--width`/`--height`. Lower it to avoid conditioner OOMs. |
| `--frames N` | 345 | Requested frame count at 24 fps; automatically snapped to a valid value. |
| `--height N` / `--width N` | 544 / 960 | Output dimensions; use multiples of 32. |
| `--steps N` | 30 | Denoising steps (sigma grid points incl. the final 0, so N-1 transformer passes). Lower values are faster but lower quality. |
| `--shift S` | 12.0 | Video flow shift. Set it to a turbo LoRA's recommended value. |
| `--audio-shift S` | 3.0 | Audio flow shift. |
| `--seed N` | 42 | Random seed. |
| `--strategy NAME` | `max_gpu` | `max_gpu`, `context_parallel`, `auto_offload`, `bf16_single`, or `multi_gpu`. |
| `--output-dir PATH` | `outputs` | Destination directory. |
| `--output NAME` | by mode | MP4 filename inside `--output-dir`. `.mp4` is added if omitted. |
| `--no-auto-download` | off | Fail instead of downloading a missing `transformer_ref` partition. |
| `--run-id ID` | — | Identifier recorded in the JSON run log. |
| `--progress-jsonl PATH` | — | Append machine-readable progress events (stages, denoise steps, completion) to `PATH`. |
| `--lora PATH[:SCALE]` | — | Apply a local LoRA to the denoiser at `SCALE` (default 1.0); repeat to stack. Needs `peft`. See [LoRA adapters](#lora-adapters). |

Run `--help` for the full argument descriptions and defaults:

```powershell
& '.venv\Scripts\python.exe' LoMMH.py --help
```

## Memory strategies

| Strategy | Intended hardware | Notes |
| --- | --- | --- |
| `max_gpu` | At least 3 CUDA GPUs, ~64 GB each | Int8 models are kept whole on dedicated GPUs. The transformer or `transformer_ref`, conditioner, and decoder/reference VAEs are placed separately. This avoids sharding a single transformer across devices. Stages run sequentially, so it lowers memory pressure but does not speed up a single clip. **`LoMMH.py` hard-rejects it (raises `SystemExit`) on any GPU below ~64 GB** — including 48 GB cards such as the RTX 6000 Ada this project was validated on — because the packed-attention allocation OOMs at high frame counts. On 40–48 GB cards use `context_parallel` (faster, needs WSL2/Linux) or `auto_offload` (single GPU + CPU streaming) instead. |
| `context_parallel` | 2+ CUDA GPUs, ~40 GB each, **WSL2/Linux only** | Int8 weights plus Ulysses context parallelism: one clip's denoise sequence is split across every GPU, so all cards work on the same clip at once. This is the strategy that lowers single-clip latency. The script spawns one worker process per GPU itself (`torch.multiprocessing`), so it is launched as plain `python` (see `run_local_cp.sh`). Needs NCCL, which the Windows PyTorch wheels lack; run it under WSL2 or native Linux. |
| `auto_offload` | One 24–32 GB GPU plus system RAM | Int8 weights with block-level transformer and leaf-level text-encoder CPU streaming. Recommended for smaller VRAM. |
| `bf16_single` | One large, typically 80 GB GPU | Full BF16 components with automatic CPU offload. |
| `multi_gpu` | Experimental legacy layout | Places the conditioner on `cuda:1` and the remaining T2VA pipeline on `cuda:0`. Use `max_gpu` for the supported explicit multi-GPU runner. |

For `max_gpu`, the default placement is:

- `cuda:0` — transformer or `transformer_ref`
- `cuda:1` — text conditioner
- `cuda:2` — video/audio VAEs and reference encoder

Change the GPU indices in the `Config` defaults in `LoMMH.py` if the workstation uses a different layout.

### Context parallelism (`context_parallel`)

`context_parallel` is the strategy for making a single clip faster by using every
GPU at once. MiniMax-H3's transformer supports Ulysses context parallelism, which
splits the packed video/audio sequence across the GPUs so the denoise loop — the
bulk of the run time — is computed in parallel. Each rank int8-quantises the
model onto its own card (about 31 GB), so cards of roughly 40 GB or more are
needed; the conditioner and decoder run per rank and are loaded and freed around
the denoise so each stage peaks near 31 GB.

Because it is a distributed run, the script spawns one worker process per GPU
itself using `torch.multiprocessing`, and each worker builds an explicit
rendezvous store with `use_libuv=False` (the Windows PyTorch wheels are built
without libuv). It is therefore launched as a plain `python` process, not through
`torchrun`.

**Windows PyTorch wheels have no NCCL**, and Ulysses context parallelism needs
NCCL's `all_to_all` collective, so `context_parallel` cannot run natively on
Windows (it fails immediately with "Distributed package doesn't have NCCL
built in"). Run it under **WSL2** instead, where the PyPI Linux `torch` wheel
bundles NCCL:

```powershell
.\run_local_cp.ps1                       # Windows (works for other strategies; NCCL-less here)
wsl -d Ubuntu -- bash run_local_cp.sh    # WSL2 (context_parallel actually runs)
```

or invoke it directly from inside WSL2; the GPU count defaults to
`torch.cuda.device_count()` and can be overridden with the `CP_WORLD_SIZE`
environment variable:

```bash
HF_HOME=/home/<user>/hf_models CP_WORLD_SIZE=4 \
  ~/minimax-venv/bin/python LoMMH.py \
  --strategy context_parallel \
  --reference-image project_2/img_1.jpg \
  --reference-image project_2/img_2.jpg \
  --prompt-file project_2/prompt.txt \
  --frames 345 --width 704 --height 384 --steps 30 \
  --output output_cp.mp4
```

All ranks run the same request with the same seed; only rank 0 prints progress
and writes the MP4 and its run log.

#### WSL2 setup notes

WSL2's paravirtualized GPU doesn't implement some CUDA APIs that both PyTorch
and NCCL assume are available by default, so two allocator settings are
required (both are applied automatically in `LoMMH.py` when it detects WSL):

- `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8` instead of
  `expandable_segments:True` — the latter relies on CUDA virtual-memory APIs
  (`cuMemCreate`/`cuMemMap`) that WSL2 doesn't support and fails with spurious
  OOM errors.
- `NCCL_CUMEM_ENABLE=0` — NCCL ≥2.18 allocates its channel buffers through the
  same CUDA VMM (`cuMem*`) APIs by default, which aborts the first collective
  (`Cuda failure 999 'unknown error'`) on WSL2. Disabling it forces NCCL onto
  the legacy `cudaMalloc` path, which works. `NCCL_P2P_DISABLE=1` is also set
  because WSL2 lacks the CUDA IPC/peer-access APIs NCCL's P2P transport needs.

One-time environment setup: build a Linux Python venv inside WSL2 with
`bash wsl_setup.sh` (installs `torch` from PyPI — the Linux wheel is CUDA +
NCCL-enabled — plus `diffusers`, `transformers`, etc.). The model cache under
`HF_HOME` (e.g. `D:\hf_models`, visible in WSL2 at `/mnt/d/hf_models`) works as
is, but loading it over the `/mnt/d` 9p mount is slow (tens of minutes for the
~190 GB MiniMax-H3 cache). For faster iteration, stage it onto WSL2's native
ext4 filesystem once with `bash stage_cache_wsl.sh` (copies into
`~/hf_models`, dereferencing the Hub's symlinks); `run_local_cp.sh`
automatically prefers the ext4 copy when present and falls back to `/mnt/d`
otherwise.

## Frame counts and resolution

MiniMax-H3 generates approximately 5–15 seconds at 24 fps. The VAE accepts frame counts of the form:

$$
N = 17n + 5
$$

within the supported range of 124–345 frames. The script rounds a requested count up to the nearest valid value and clamps it to that range. For example:

- 124 frames ≈ 5.2 seconds
- 345 frames ≈ 14.4 seconds

The default resolution is 960×544. Both dimensions should be multiples of 32; reducing the resolution can substantially reduce runtime and memory use.

## Output

Generated files are written to `outputs\` by default. The default names are:

- `minimax_h3_t2va.mp4`
- `minimax_h3_fl2va.mp4`
- `minimax_h3_ref2va.mp4`

Each output is an MP4 containing the generated video and audio. A JSON run log with the same base filename is saved beside it (for example, `sample2.json`). The log records the prompt, input paths, requested and actual frame counts, generation settings, output path, command line, and runtime versions. Use `--output-dir` and `--output` to customize the destination and filename.

## Troubleshooting

- **Snapshot not found:** verify that the base snapshot exists under `D:\hf_models\hub\models--MiniMaxAI--MiniMax-H3\snapshots\...` and contains `modular_model_index.json`.
- **`ref2va` partition missing:** run `download_transformer_ref.py`; allow approximately 61.7 GiB for `transformer_ref` and verify with `--check`.
- **VRAM or host-memory pressure:** use `--strategy auto_offload`, reduce `--frames`, lower `--width`/`--height`, or reduce `--steps`.
- **Device mismatch errors:** do not shard one transformer across GPUs. Use the provided `max_gpu` placement instead.
- **Prompt appears corrupted or uses unexpectedly high memory:** put non-ASCII text in a UTF-8 file and pass it with `--prompt-file`.
- **OOM during "Encoding prompt" with reference images:** lower `--reference-short-edge` or switch to `auto_offload` (see `run_ref2va_offload.sh`).
- **OOM during "Encoding prompt" with a reference video:** lower `--reference-video-short-edge` (e.g. 384) or `--frames`.
- **Video edit copies the source unchanged:** write the prompt in the structured full-reference format (see [Video editing](#video-editing-with-ref2va)), match the real shots, and describe the change in text. Replacing a face from a reference image is not supported.
- **`context_parallel` fails with "Distributed package doesn't have NCCL built in":** run it under WSL2/Linux, not native Windows.
- **`--lora` fails with a size mismatch:** the LoRA was trained against a pruned checkpoint and does not fit the full MiniMax-H3 model.
- **`--lora needs PEFT`:** install it in the GPU venv (`~/minimax-venv/bin/pip install peft`).
- **Slow generation:** reduce `--steps` and resolution, use a [turbo LoRA](#turbo-few-step-loras), or use `context_parallel` across several GPUs (WSL2/Linux).

## Credits

- MiniMax-H3 model: `MiniMaxAI/MiniMax-H3`
- Diffusers modular pipeline: Hugging Face Diffusers
