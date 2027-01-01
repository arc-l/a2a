<div align="center">

# A2A-AffordGen

**Agent-assisted annotation pipeline for task-conditioned part-affordance data**

Part of [**Affordance2Action (A2A)**](https://arc-l.github.io/a2a/) ·
[Project Page](https://arc-l.github.io/a2a/)

</div>

---

A2A-AffordGen is the data engine behind **A2A-Bench**. It scales up
scene-level, task-conditioned, one-to-many part-affordance annotation by pairing
two models:

1. **An AffordGen annotator** — a Qwen vision-language model fine-tuned to *act* as
   an interactive segmentation agent. Given an image, a part description, and the
   current (semi-transparent green) mask, it predicts the next **click point**
   that improves the mask. [SAM3](https://github.com/facebookresearch/sam3) turns
   each click into a mask, and the loop repeats until the mask converges. This
   imitates how a human annotator clicks to carve out a region, following
   [SegAgent (CVPR 2025)](https://github.com/aim-uofa/SegAgent) but with a SAM3
   backend and affordance parts.
2. **A labeler VLM** (Qwen3-VL-32B-Instruct, served locally via vLLM) — given an
   object and a candidate part mask, it names the **part** and proposes up to five
   **affordance task instructions**: ORPS (oracle referring) queries that name the
   part and TRPS (task reasoning) queries that state only the task.

This folder contains everything needed to **(a) build the training/annotation
data, (b) train the AffordGen annotator, (c) evaluate it, and (d) run
multi-instance generation (MAG) on new scenes.** It does *not*
ship model weights or datasets — see [Models & data](#models--data) for where to
get those.

> **Relationship to the other A2A components.** A2A-AffordGen prompts frozen
> **SAM3** through the `sam3` package; install it as a dependency (below).
> **A2A-GroundingModel** is a separate component, and the benchmark this
> pipeline produces is **A2A-Bench**.

---

## Repository layout

```
A2A-AffordGen/
├── data_process/                     # (1) build data
│   ├── gen_object_crop_traj.py       #   part masks → cropped object → SAM3 click trajectory
│   ├── gen_part_captions.py          #   caption each part with the labeler VLM
│   ├── gen_affordgen_train_data.py    #   trajectories → ms-swift JSONL (multi-step, mask overlays)
│   ├── gen_vlm_traj_data.py          #   trajectories → JSONL (single first-click variant)
│   ├── validate_train_data.py        #   sanity-check the generated JSONL
│   ├── build_val_gt_manifest.py      #   build the evaluation manifest (val_manifest.jsonl)
│   ├── build_val_overlap.py          #   add overlap/ambiguity info to the manifest
│   ├── build_v2_bbox_index.py        #   index Objects365-v2 bboxes (used by trajectory gen)
│   ├── data_checker.py               #   visual spot-checks of masks/trajectories
│   └── data_from_other_work/         #   agent-assisted expansion from external datasets
│       ├── start_vllm_qwen3.sh       #     launch the labeler VLM (vLLM, OpenAI API)
│       ├── filter_and_unify_other_data.py   # unify external masks + first-pass VLM labels
│       ├── cleaning_chain/           #     LLM/VLM quality control (judge & filter)
│       ├── orps_trps_chain/          #     oracle referring (ORPS) + task reasoning (TRPS) instructions
│       └── instruct_part_label/      #     variant of the chain for InstructPart-style inputs
├── train/                            # (2) train the annotator (ms-swift)
│   ├── train_affordgen_full.sh        #   full fine-tune (DeepSpeed ZeRO-3)
│   ├── train_affordgen_lora.sh        #   LoRA fine-tune (DeepSpeed ZeRO-2)
│   └── plot_training_curve.py        #   plot loss/eval curves from the run logs
├── inference/                        # (3) evaluate
│   ├── infer_affordgen.py             #   AffordGen + SAM3 click loop, reports IoU vs GT
│   ├── run_infer_affordgen_full.sh    #   wrapper for a full-finetune checkpoint
│   ├── run_infer_affordgen_lora.sh    #   wrapper for a LoRA checkpoint
│   ├── infer_sam3_text_baseline.py   #   zero-shot SAM3+text baseline (no agent)
│   └── run_infer_sam3_text_baseline.sh
├── mag/                              # (4) multi-instance generation (MAG)
│   ├── infer_mag.py                  #   SAM3 text + Grounding DINO routing around the SAG loop
│   └── run_infer_mag.sh              #   wrapper for a manifest of scenes
├── third_party/                      # how to obtain external deps (SimpleClick, sam3, Grounding DINO) — not bundled
├── requirements.txt                  # core pip deps
└── env.full.txt                      # exact frozen environment (reference)
```

Every script reads its paths from CLI flags or environment variables; run any
script with `-h/--help`, or read its top-of-file docstring, for the full option
list. The defaults assume the [data/model layout](#models--data) below.

---

## Installation

```bash
conda create -n affordance python=3.10 -y
conda activate affordance

# 1) PyTorch — pick the build that matches your CUDA (see pytorch.org)
pip install torch torchvision

# 2) Core deps for this folder
pip install -r requirements.txt

# 3) Training backend
pip install ms-swift deepspeed

# 4) Labeler-VLM server (only needed for the VLM annotation steps)
pip install vllm

# 5) SAM3, the frozen click backend. Install the `sam3` package into this
#    environment so that every script can `import sam3`:
#      pip install -e /path/to/sam3
#    (https://github.com/facebookresearch/sam3). See third_party/README.md.

# 6) SimpleClick — provides the interactive `isegm.inference.clicker.Clicker` used
#    during trajectory generation. Clone it into third_party/ (not bundled here):
#      git clone https://github.com/uncbiag/SimpleClick third_party/SimpleClick
#    gen_object_crop_traj.py adds that path to sys.path. See third_party/README.md.
```

> The exact versions we ran are pinned in `env.full.txt`. `numpy<2` is required
> by both `sam3` and `ms-swift`.

---

## Models & data

Nothing large is committed to this repo. The script defaults expect this layout
(symlink your real locations here, or override every path via flags / env vars):

```
models/
├── Qwen3.5-9B/                 # VL backbone fine-tuned into the AffordGen annotator
├── Qwen3-VL-32B-Instruct/      # labeler VLM (served via vLLM)
└── sam3/sam3.pt                # SAM3 checkpoint (frozen click backend)

data/
└── affordance/
    ├── affordgen_train/         # train.jsonl / val.jsonl (built by data_process)
    ├── train_and_val/val_set/  # images/, gt_mask/, val_manifest.jsonl (evaluation)
    └── ...                      # raw/intermediate data produced by the pipeline
```

| Asset | What it is | Where to get it |
|---|---|---|
| **AffordGen annotator (LoRA)** | Our trained checkpoint — load with `inference/infer_affordgen.py` | [Hugging Face](https://huggingface.co/LitaoLiu/a2a/tree/main/A2A-AffordGen-LoRA) |
| **AffordGen training data** | 149,134 training records with RGB/overlay images | [Hugging Face](https://huggingface.co/datasets/LitaoLiu/a2a); [extraction and path instructions](../A2A-Bench#download) |
| **A2A-Bench training pool** | 43,179 grounding training records with images and masks | [Hugging Face](https://huggingface.co/datasets/LitaoLiu/a2a); [instructions](../A2A-Bench#download) |
| **A2A-Bench evaluation sets** | SAG, MAG and TRPS: 200 queries each | [Hugging Face](https://huggingface.co/datasets/LitaoLiu/a2a); [instructions](../A2A-Bench#evaluation-sets) |
| **A2A-GroundingModel weights** | Fine-tuned A2A-GroundingModel checkpoint | [Hugging Face](https://huggingface.co/LitaoLiu/a2a); [usage notes](../A2A-GroundingModel) |
| **Qwen3.5-9B**, **Qwen3-VL-32B-Instruct** | Base models | Their official model hubs |

The training release contains `A2A-AffordGen-train/train.jsonl` with `messages` and
`images` fields. Image paths are relative to the manifest directory and use the
shared `../assets/` tree. Resolve these paths before handing records to a training
tool that expects absolute paths. The evaluation sets are a separate download.

---

## Quick start (TL;DR)

```bash
# A. Build the AffordGen training data from filtered click trajectories
python data_process/gen_affordgen_train_data.py \
    --input_dir  data/affordance/trajs_dataset_after_filter \
    --output_dir data/affordance/affordgen_train \
    --output_jsonl data/affordance/affordgen_train/train.jsonl

# B. Train the annotator with LoRA (the paper fine-tunes Qwen3.5-9B with LoRA)
BASE_MODEL=models/Qwen3.5-9B OUTPUT_DIR=runs/affordgen_lora \
    bash train/train_affordgen_lora.sh

# C. Evaluate it (agent + SAM3 click loop, reports gIoU / cIoU / P@50)
CKPT=runs/affordgen_lora/checkpoint-XXXX \
    bash inference/run_infer_affordgen_lora.sh
```

The rest of this README explains each stage in detail.

---

## 1. Data processing

There are three sub-pipelines. Most users only need **1.1 + 1.2**; **1.3** is
how we grew the benchmark by importing external affordance datasets.

### 1.1 Build AffordGen training data (click-trajectory imitation)

The annotator learns from *click trajectories*: sequences of (mask → click →
better mask) steps that reach a target part mask.

1. **Generate trajectories** — for each labeled part mask, crop to the full
   object box, then run a SAM3 click loop that keeps clicking until the IoU
   stops improving:
   ```bash
   python data_process/gen_object_crop_traj.py \
       --sam3_ckpt models/sam3/sam3.pt \
       --output_dir data/affordance/traj_and_cropped_images \
       --output_json data/affordance/traj_and_cropped_images/trajs_raw.json \
       --gpus 0
   ```
   We then keep only high-quality trajectories (final-step **IoU ≥ 0.7**); the
   filtered file is referred to below as `trajs_dataset_after_filter` /
   `trajs_filtered.json`.

2. **(optional) Re-caption parts** with the labeler VLM, so each trajectory has
   a clean natural-language part description (start the server first — see 1.3):
   ```bash
   python data_process/gen_part_captions.py \
       --input_dir  data/affordance/trajs_dataset_after_filter \
       --output_dir data/affordance/trajs_with_captions \
       --workers 4 --api_url http://localhost:8000/v1
   ```

3. **Convert to ms-swift JSONL** — turn every click step into one training
   example (image + green overlay of the previous mask → predict the next
   point). This produces `train.jsonl` / `val.jsonl`:
   ```bash
   python data_process/gen_affordgen_train_data.py \
       --input_dir  data/affordance/trajs_dataset_after_filter \
       --output_dir data/affordance/affordgen_train \
       --output_jsonl data/affordance/affordgen_train/train.jsonl
   ```
   `gen_vlm_traj_data.py` is an alternative that emits only the first click per
   instance (no mask overlays) if you want a lighter, single-step dataset.

4. **Validate**:
   ```bash
   python data_process/validate_train_data.py --jsonl data/affordance/affordgen_train/train.jsonl
   ```

### 1.2 Build the evaluation manifest

Evaluation reads a flat `val_manifest.jsonl` (one record per part query, with a
ground-truth mask). Build it from your val split:

```bash
python data_process/build_val_gt_manifest.py     # → val_manifest.jsonl
python data_process/build_val_overlap.py         # adds overlap/ambiguity fields
```

See [Data formats](#data-formats) for the manifest schema.

### 1.3 Agent-assisted expansion from external datasets (`data_from_other_work/`)

This is the pipeline that imports masks from external affordance datasets
(RAGNet, GraspNet, HANDAL, 3DOI, InstructPart, …) and turns them into A2A-style
one-to-many annotations using the labeler VLM.

```bash
# 0) Start the labeler VLM (OpenAI-compatible server on :8000)
VLM_MODEL=models/Qwen3-VL-32B-Instruct \
    bash data_process/data_from_other_work/start_vllm_qwen3.sh

# 1) Unify external masks to 0/1 and get a first pass of part + task labels
python data_process/data_from_other_work/filter_and_unify_other_data.py \
    --pkl   /path/to/source.pkl \
    --base-dir data/affordance/RAGNet/data \
    --output-dir runs/unify_out \
    --server-url http://localhost:8000

# 2) Quality control (judge mask quality / label correctness / object count,
#    then keep the good ones). See each script's --help:
#    cleaning_chain/{judge_quality, judge_affordance_label, judge_object_count_mllm,
#                    select_adaptive_quality_from_count, extract_yes_annotations,
#                    build_keep_quality_only_by_object_bbox, merge}.py

# 3) Generate the one-to-many instructions, then merge to the final part_list:
#    orps_trps_chain/build_annotation_input_from_count_filtered.py
#    orps_trps_chain/annotate_orps_from_affordance_mllm.py   # ORPS: oracle referring part segmentation
#    orps_trps_chain/annotate_trps_from_affordance_mllm.py   # TRPS: task reasoning part segmentation
#    orps_trps_chain/merge_orps_trps_to_part_list.py
#    orps_trps_chain/split_final_annotations_by_count.py
```

`instruct_part_label/` is the same idea specialized for InstructPart-style
inputs. Each step is a small, single-purpose script with its own `argparse`
flags — read the top of the file for inputs/outputs.

---

## 2. Training

Training uses [ms-swift](https://github.com/modelscope/ms-swift) to fine-tune the
Qwen-VL backbone on `train.jsonl`. Two recipes are provided:

```bash
# LoRA (frozen backbone; the paper fine-tunes Qwen3.5-9B with LoRA)
BASE_MODEL=models/Qwen3.5-9B \
TRAIN_JSONL=data/affordance/affordgen_train/train.jsonl \
OUTPUT_DIR=runs/affordgen_lora \
CUDA_VISIBLE_DEVICES=0,1 \
    bash train/train_affordgen_lora.sh

# Full fine-tune (DeepSpeed ZeRO-3)
BASE_MODEL=models/Qwen3.5-9B \
TRAIN_JSONL=data/affordance/affordgen_train/train_step0_3x.jsonl \
OUTPUT_DIR=runs/affordgen_full \
CUDA_VISIBLE_DEVICES=0,1 \
    bash train/train_affordgen_full.sh
```

Override any of `BASE_MODEL`, `TRAIN_JSONL`, `VAL_JSONL`, `OUTPUT_DIR`,
`CUDA_VISIBLE_DEVICES`, `NPROC`, `MASTER_PORT` from the environment;
hyper-parameters live inside the scripts. Checkpoints are written to
`OUTPUT_DIR/checkpoint-*`.

```bash
# Plot loss / eval curves from a run (pass ms-swift's logging.jsonl)
python train/plot_training_curve.py runs/affordgen_lora/<run>/logging.jsonl
```

> **Note on `train_step0_3x.jsonl`** — the full-finetune recipe oversamples the
> step-0 (no-overlay) examples about 3×: build it by appending the step-0 rows of
> `train.jsonl` to it twice. The LoRA recipe trains directly on `train.jsonl`.

---

## 3. Testing / evaluation

### AffordGen annotator (agent + SAM3 click loop)

> **Pretrained checkpoint:** our LoRA annotator is on
> [Hugging Face](https://huggingface.co/LitaoLiu/a2a/tree/main/A2A-AffordGen-LoRA).
> Download it and set `CKPT=checkpoints/A2A-AffordGen-LoRA`:
>
> ```bash
> hf download LitaoLiu/a2a --include "A2A-AffordGen-LoRA/*" --local-dir checkpoints
> ```
>
> The base model `Qwen/Qwen3.5-9B` is fetched from the Hub on first use; edit
> `base_model_name_or_path` in `adapter_config.json` to use a local copy.

Runs the trained VLM and SAM3 over the manifest, applying up to `--max_steps`
clicks per image (eight in the paper). By default (`--stop_rule predicted`) the
loop stops as in Alg. 1 of the paper, using only the policy's own predictions:
before a click whose predicted gain is below `--delta_min`, or after a click
whose predicted next IoU exceeds `--tau_iou`. The SAG output is the final mask.
`--stop_rule gt` instead stops on the IoU against the ground truth
(`--stop_iou`, or the first drop), which is an oracle setting. The script
reports gIoU, cIoU, P@50 and P@50–95 against the ground-truth masks for the
final mask (the SAG output), the first step, and the best step along the
trajectory (picked with the ground truth, for reference):

```bash
CKPT=runs/affordgen_lora/checkpoint-XXXX \
SAM3_CKPT=models/sam3/sam3.pt \
MANIFEST=data/affordance/train_and_val/val_set/val_manifest.jsonl \
N_IMAGES=1167 \
    bash inference/run_infer_affordgen_lora.sh     # or run_infer_affordgen_full.sh
```

Or call the script directly for the full option list:

```bash
python inference/infer_affordgen.py \
    --ckpt CKPT --sam3 models/sam3/sam3.pt \
    --manifest MANIFEST --n_images 100 --max_steps 8 \
    --stop_rule predicted --delta_min 0.0 --tau_iou 0.95 --gpu 0
```

### Zero-shot SAM3 + text baseline

```bash
N_IMAGES=1167 bash inference/run_infer_sam3_text_baseline.sh
```

---

## 4. Multi-instance affordance generation (MAG)

`inference/infer_affordgen.py` runs **single-instance generation (SAG)**: the
click policy refines one part mask on one object crop. **MAG** extends it to
cluttered multi-object scenes, where one ORPS prompt such as
`handle of the nightstand` can refer to several instances. For scene `I` and
prompt `P`, SAM3 text prompting supplies candidate masks `(m_i, s_i)` and
Grounding DINO supplies object boxes. MAG routes every instance through one of
three branches:

1. **Direct accept** (`s_i ≥ τ`): keep the confident SAM3 mask as-is.
2. **SAG-refine** (`s_i < τ`): use the low-confidence mask as the SAG seed
   inside its matched Grounding DINO crop. Pixels outside the seed dilated by
   kernel `K` are filled with neutral gray, so neighbouring objects do not
   attract clicks.
3. **SAG-from-scratch** (no matched mask): run SAG from an empty mask in each
   Grounding DINO box that no SAM3 mask was matched to, including scenes where
   SAM3 finds no mask.

Refined crop masks are mapped back to scene coordinates. Each instance mask is
kept, and their union is the multi-region annotation, so the output supports
one-to-many supervision instead of reducing a scene to one target. MAG reuses
the SAG click policy without retraining; `mag/infer_mag.py` imports the SAG
loop from `inference/infer_affordgen.py`. TRPS instructions for the resulting
masks are authored afterwards by the labeler VLM (section 1.3); MAG only
produces the ORPS masks.

**Extra dependency.** Grounding DINO is loaded through `transformers`
(`AutoModelForZeroShotObjectDetection`, default
`IDEA-Research/grounding-dino-base`). It is downloaded from the Hugging Face
Hub on first use; pass a local directory to `--gd_model_id` for offline runs.
MAG also needs `opencv-python-headless` and `torchvision` (already listed
above).

**Run it.** You can give a single image with one or more prompts:

```bash
python mag/infer_mag.py \
    --ckpt runs/affordgen_lora/checkpoint-XXXX \
    --sam3 models/sam3/sam3.pt \
    --image scene.jpg \
    --prompt "drawer of the nightstand" --prompt "handle of the nightstand" \
    --routing paper \
    --sam3_candidate_thresh 0.5 --tau 0.6 \
    --box_thresh 0.25 --text_thresh 0.20 \
    --match_metric containment --match_thresh 0.5 \
    --dilate_kernel 51 --delta_min 0.0 --tau_iou 0.95 \
    --max_steps 8 \
    --out_dir runs/mag_demo --gpu 0
```

The values shown are the defaults, so the same run can be started with only
`--ckpt`, `--sam3`, `--image`, `--prompt` and `--out_dir`; they are written out
here because they are the parameters most worth adjusting (see **Main
parameters** below).

Or give a JSONL manifest. Each line has an `image_path` (relative to the
manifest or absolute) and either `prompts` (a list of ORPS strings), `prompt`,
or an A2A-Bench-style `part_list` (`object`, `part`, `affordance`,
`instruction`; the prompt is built as `"<part> of the <object>"`):

```json
{"image_path": "images/scene_001.jpg", "prompts": ["lens of the glasses", "frame of the glasses"]}
```

```bash
python mag/infer_mag.py --ckpt CKPT --sam3 models/sam3/sam3.pt \
    --manifest scenes.jsonl --out_dir runs/mag_batch \
    --tau 0.6 --box_thresh 0.25 --dilate_kernel 51 --max_steps 8 --gpu 0

# or the wrapper, which exposes the main parameters as environment variables:
CKPT=... MANIFEST=scenes.jsonl OUT_DIR=runs/mag_batch \
    TAU=0.6 BOX_THRESH=0.25 DILATE_KERNEL=51 MAX_STEPS=8 \
    bash mag/run_infer_mag.sh
```

Grounding DINO is queried with the object name parsed from `"<part> of the
<object>"`. Use `--object_class` in single-image mode, or `object` in
`part_list`, to set it explicitly.

**Main parameters.** The paper fixes the click cap at eight clicks and does not
list the other values. The defaults below are reasonable starting points for
everyday indoor scenes. Run `python mag/infer_mag.py -h` for every option.

| Flag (wrapper variable) | Default | What it controls | When to change it |
|---|---|---|---|
| `--routing` (`ROUTING`) | `paper` | `paper` (Alg. 1): SAM3 candidates and Grounding DINO boxes are always both computed and matched; unmatched boxes get SAG-from-scratch. `sam3_first`: Grounding DINO only when SAM3 returns nothing; low-score seeds are refined inside the tight box of the seed | `sam3_first` (with `--dilate_kernel 0`) is faster when SAM3 already finds every instance |
| `--sam3_candidate_thresh` (`SAM3_CANDIDATE_THRESH`) | `0.5` | minimum SAM3 text score for a candidate mask | lower to recall more weak instances; raise if SAM3 fires on unrelated parts |
| `--tau` (`TAU`) | `0.6` | candidates with score ≥ τ are accepted directly; the rest are refined by SAG | raise for more SAG refinement (slower, tighter masks); lower for speed |
| `--box_thresh` / `--text_thresh` (`BOX_THRESH` / `TEXT_THRESH`) | `0.25` / `0.20` | Grounding DINO detection thresholds | lower if objects are missed; raise if spurious boxes start SAG-from-scratch runs |
| `--match_metric`, `--match_thresh` (`MATCH_METRIC`, `MATCH_THRESH`) | `containment`, `0.5` | how a SAM3 candidate claims a Grounding DINO box | `iou` with `0.3` gives one box per mask |
| `--dilate_kernel` (`DILATE_KERNEL`) | `51` | kernel `K` (pixels, applied `--dilate_iters 2` times) around the seed; pixels outside are grayed out. `0` grays out exactly at the seed edge | smaller keeps SAG closer to the seed; larger lets it grow beyond an under-segmented seed |
| `--delta_min` (`DELTA_MIN`) | `0.0` | `Δ_min`: SAG stops before a click whose predicted gain (predicted next IoU minus the policy's current-IoU estimate) is below this | raise to stop earlier and keep more of the seed; a large negative value disables it |
| `--tau_iou` (`TAU_IOU`) | `0.95` | `τ_iou`: SAG applies the click and stops once the predicted next IoU exceeds this | lower for fewer clicks |
| `--max_steps` (`MAX_STEPS`) | `8` | click cap per SAG run (paper: eight clicks) | fewer for speed |
| `--max_box_area_ratio` | `0.7` | drops boxes and SAM3 masks covering more of the image than this | lower for close-up scenes with one dominant object |
| `--crop_margin` | `0.0` | relative margin added around each SAG crop | increase if parts touch the crop border |

Points to be aware of:

- **Box matching** (`--routing paper`). A SAM3 candidate claims the Grounding DINO box that
  contains most of its bounding box (`--match_metric containment
  --match_thresh 0.5`). Several parts may share one object box. A low-score
  candidate without a matched box is refined in the extent of its dilated seed.
- **SAG stopping.** No reference mask exists at annotation time, so SAG stops
  on its own predictions, as in Alg. 1: before each click it stops if the
  predicted gain is below `--delta_min`; after applying a click it stops if the
  predicted next IoU exceeds `--tau_iou`; it applies at most `--max_steps`
  clicks (it also stops if the policy repeats a click or its answer cannot be
  parsed). The output is the mask after the last applied click, or the seed if
  no click was applied. The seed is also passed to SAM3 as `mask_input` for the
  first click (`--no_seed_mask_input` disables this).
- **Whole-image fallback.** If neither SAM3 nor Grounding DINO finds anything,
  SAG runs on the full image. Disable it with `--no_whole_image_fallback`.
- **Routing.** The default `--routing sam3_first` calls Grounding DINO only
  when SAM3 returns no candidate, and refines low-score seeds inside the tight
  box of the seed mask, without box matching (the box-matching rule above then
  does not apply). `--routing paper` always runs both SAM3 and Grounding DINO
  and matches candidates to boxes, so boxes without a SAM3 candidate get a
  SAG-from-scratch run; it is slower and is usually combined with
  `--dilate_kernel 51`.

**Outputs** (under `--out_dir`):

```
records.jsonl                                one record per (image, prompt)
run_config.json                              resolved settings of the run
<image_stem>/<prompt_slug>/instance_XX.png   binary mask per instance, scene resolution
<image_stem>/<prompt_slug>/merged.png        union of the instance masks
<image_stem>/<prompt_slug>/overlay.png       one colour per instance; tag A / R / S / W =
                                             direct accept / SAG-refine / SAG-from-scratch /
                                             whole-image fallback; matched box outlined
```

Each line of `records.jsonl` follows the grounding-record fields of the
[A2A-Bench training pool](../A2A-Bench#download): `image_path`, `mask_path`
(the merged mask), `instance_mask_paths`, `object_name`, `part_name`,
`part_phrase` (the ORPS prompt), `affordance`, `tasks`, `source`
(`A2A-AffordGen-MAG`) and `split`. Paths are relative to `--out_dir`.
`affordance`, `tasks` and `split` are copied from a `part_list` manifest when
present and are otherwise empty. An extra `mag` field records the routing for
each instance: branch, SAM3 score, Grounding DINO box and score, crop box,
clicks in scene coordinates, and the seed-versus-refine decision.

> MAG masks are automatic proposals. SAM3 can fire on similar parts of other
> objects (for example drawer handles of a bed when the prompt asks for a
> nightstand), and SAG never abstains. In A2A-Bench, MAG output went through
> human review (accept / correct / reject) before use. Review the masks before
> using them as training or evaluation labels.

---

## Data formats

**Training (`train.jsonl` / `val.jsonl`)** — one ms-swift chat record per click
step; `images` lists the image(s) referenced by the `<image>` token:

```json
{
  "messages": [
    {"role": "user", "content": "<image>\nPlease optimize the semi-transparent green mask ... The object description is as follows: <ref>handle of the jug</ref>"},
    {"role": "assistant", "content": "<ref>handle of the jug</ref> Current IOU: 0.94, Positive point: (412, 530), Predicted next IOU: 0.97"}
  ],
  "images": ["data/affordance/affordgen_train/cropped_images/xxxx.jpg"]
}
```
Click coordinates are integers; `gen_affordgen_train_data.py` normalizes them to
`[0, 1000]` (`x = col/W*1000`, `y = row/H*1000`).

**Evaluation manifest (`val_manifest.jsonl`)** — one record per part query:

```json
{
  "image_name": "1009786005_..._o-faucet-handle.jpg",
  "image_path": "images/1009786005_..._o-faucet-handle.jpg",
  "description": "handle of the faucet",
  "gt_mask_path": "gt_mask/.../handle_of_the_faucet.png",
  "gt_bbox": "[1600.0, 371.0, 274.0, 190.0]",
  "height": "1500", "width": "2000",
  "source_file": "instructpart_testA_..._filter.json"
}
```

**Raw trajectory (`trajs_*.json`)** — `{"info": {...}, "data": [ {image_name,
height, width, gt_ann{caption,object,part,segmentation(RLE),bbox,area},
clicks_list[{idx, coor:[row,col], is_positive, mask(RLE), iou}]} ]}`.

---

## Acknowledgements

This pipeline builds on [SegAgent](https://github.com/aim-uofa/SegAgent)
(CVPR 2025, BSD-2-Clause) for the human-like click-annotation formulation, uses
[SAM3](https://github.com/facebookresearch/sam3) as the segmentation backend and
[SimpleClick](https://github.com/uncbiag/SimpleClick) for the interactive
`Clicker`, uses [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
(through `transformers`) for object boxes in MAG, and trains with [ms-swift](https://github.com/modelscope/ms-swift).
External affordance datasets imported via `data_from_other_work/` retain their
own licenses; please cite and comply with each source.

## Citation

```bibtex
@article{liu2026a2a,
  title   = {Affordance2Action: Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation},
  author  = {Liu, Litao and Han, Yifan and Yi, Pengfei and Yu, Wenbo and Wang, Hanqing and
             Du, Haoran and Yuan, Enze and Yuan, Zilin and Feng, Ruiding and Liu, Michael and
             Zhang, Qi and Yu, Jingjin},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {12},
  number  = {2},
  pages   = {2521--2528},
  year    = {2027},
  doi     = {10.1109/LRA.2026.3764850}
}
```
