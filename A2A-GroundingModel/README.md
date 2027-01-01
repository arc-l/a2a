# A2A-GroundingModel

Task-conditioned part grounding for Affordance2Action: given an image and a task
instruction ("open the microwave", "pour the tea"), predict the mask of the
object part that the task acts on. The model is SAM3 with the SAM3-I
instruction adapters plus text-conditioned visual prompts, trained in three
stages (oracle part descriptions, task instructions, joint) with the SAM3
backbone frozen.

This directory holds the inference, evaluation and training code for the
released weights. It imports model components, the data pipeline, the losses
and the trainer from [SAM3-I](https://github.com/debby-0527/SAM3-I) and does not
bundle SAM3 or SAM3-I source.

> **Status of the training code.** The original training source for the
> visual-prompt module was not available when this release was prepared. The
> code here is a reconstruction: its model definition loads the released
> checkpoint with `strict=True` (all 3,486 tensors, no missing or unexpected
> keys), the optimizer it builds has the same parameter groups and state shapes
> as the optimizer saved with the original run, and the losses and schedule
> follow the paper and SAM3-I. Details that the checkpoint does not determine
> are listed under [Reconstruction notes](#reconstruction-notes). Retraining
> with this code is not guaranteed to give the released weights.

## Layout

```
A2A-GroundingModel/
├── a2a_grounding/
│   ├── model.py              # A2AGroundingModel + build_a2a_grounding_model (strict loading, freezing, routing)
│   ├── visual_prompt.py      # text-conditioned visual prompts (local_affordance_prompt.*)
│   ├── predictor.py          # preprocessing + post-processing for inference
│   ├── metrics.py            # gIoU / cIoU / P@50 / P@50-95
│   └── train_utils.py        # step-limited trainer for smoke tests
├── configs/
│   ├── a2a_base.yaml         # shared Hydra config (data, loss, optimizer, schedule)
│   ├── a2a_stage1_orps.yaml  # Stage I   (oracle route)
│   ├── a2a_stage2_trps.yaml  # Stage II  (task route)
│   └── a2a_stage3_joint.yaml # Stage III (joint, KL + disagreement-weighted loss)
├── scripts/
│   ├── infer.py              # (image, instruction) -> mask, overlay, scores
│   ├── evaluate.py           # batch evaluation over a manifest
│   ├── prepare_training_data.py  # A2A-Bench training pool -> COCO-style training JSON
│   └── train.py              # launches SAM3-I's trainer with the configs above
├── third_party/README.md     # how to get SAM3-I and SAM3 weights
└── requirements.txt
```

## Install

```bash
conda create -n a2a-grounding python=3.10 -y && conda activate a2a-grounding
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick your CUDA
pip install -r requirements.txt
git clone https://github.com/debby-0527/SAM3-I third_party/SAM3-I
git -C third_party/SAM3-I checkout 5656d47bef4f48f9b1952b2a30cde9594b3f7d39
pip install -e third_party/SAM3-I/sam3
```

See [`third_party/README.md`](third_party/README.md) for details and for the
SAM3 base weights (only needed to train Stage I from scratch). Run the scripts
from this directory.

## Weights

[Download from Hugging Face (`LitaoLiu/a2a`)](https://huggingface.co/LitaoLiu/a2a)
(mirror: [Rutgers Box `model/`](https://rutgers.app.box.com/s/inc77v41aehwfdyp6utwmxpmhrwo1j2p/folder/435640657467)).

```bash
hf download LitaoLiu/a2a A2A-GroundingModel.pt grounding_config.json SHA256SUMS --local-dir checkpoints
```

| File | Purpose |
|---|---|
| `A2A-GroundingModel.pt` | Model tensors and adapter metadata; 7,292,676,741 bytes |
| `grounding_config.json` | Grounding export configuration |
| `SHA256SUMS` | File checksums |

The checkpoint holds the model tensors and the adapter configuration; optimizer
state is removed. Its metadata records `inst_stage=3` (Stage III) and `epoch=6`.

```bash
sha256sum checkpoints/A2A-GroundingModel.pt
# 3525a9163afe21b496add640614d05b1011e8cd5f5aff4d16a4b1a0fedc4936c
```

Load it with this package (`build_a2a_grounding_model`), not with SAM3-I's
`build_sam3_image_model`: the upstream loader filters unknown keys and silently
drops the visual-prompt tensors (`local_affordance_prompt.*`) and the
pixel-decoder adapters, so the resulting model is not the released one.

## Inference

```bash
python scripts/infer.py \
    --checkpoint checkpoints/A2A-GroundingModel.pt \
    --image examples/kitchen.jpg \
    --instruction "open the microwave oven" \
    --out_dir outputs/demo
```

For each image this writes `<name>_mask.png` (union of all detections scoring at
least `--threshold`, default 0.5), `<name>_overlay.jpg` and `<name>.json`
(scores, boxes). Several `--image` paths can share one instruction or take one
instruction each.

`--route task` (default) is the task route used at deployment; `--route oracle`
runs the oracle route, which expects a part description such as "handle of the
mug". The text-conditioned visual prompts are applied on the task route only;
the oracle route runs the ViT trunk without them. From Python:

```python
from a2a_grounding import build_a2a_grounding_model
from a2a_grounding.predictor import GroundingPredictor
from PIL import Image

model = build_a2a_grounding_model("checkpoints/A2A-GroundingModel.pt", device="cuda")
predictor = GroundingPredictor(model, threshold=0.5)
out = predictor.predict([Image.open("kitchen.jpg").convert("RGB")], ["open the microwave oven"])[0]
mask = out["mask"]          # (H, W) bool, union of detections
```

The model is trained at 1008×1008. `build_a2a_grounding_model(..., resolution=R)`
builds it for another square input size R (a multiple of 14; pass the same R to
`GroundingPredictor`). No learned tensor depends on R: only the RoPE tables of
the four global-attention ViT blocks (`*.attn.freqs_cis`, fixed functions of the
patch grid) are recomputed for the new grid; every other tensor is loaded strictly.
A2A-Policy uses R = 336 in simulation and 448 on the robot, and reads the
multi-scale features through `model.encode_for_policy(images, instructions)`.

## Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/A2A-GroundingModel.pt \
    --manifest data/eval/queries.jsonl \
    --out_dir outputs/eval
```

The manifest is either

* JSON Lines, one query per line, paths relative to `--root` (default: the
  manifest's directory):
  `{"image_path": "...", "mask_path": "...", "instruction": "..."}`.
  Records in the A2A-Bench training-pool format (no `instruction` field) also
  work: `--query trps` takes `tasks[--task_index]`, `--query orps` takes
  `part_phrase`. Without `mask_path`, the union of `instance_mask_paths` is the
  reference mask.
* a COCO-style JSON as written by `scripts/prepare_training_data.py`
  (`text_inst_input` per image, RLE annotations);
  `--query trps` uses `complex_query[0]`, `--query orps` uses `simple_query[0]`,
  and all annotations of an image form one reference mask.

For each query, the prediction is the union of the detections above
`--threshold` and the reference is the union of the ground-truth masks. With
J = |P ∩ G| / |P ∪ G| per query (J = 1 when both are empty):

| Metric | Definition |
|---|---|
| gIoU | mean of J over queries |
| cIoU | Σ\|P ∩ G\| / Σ\|P ∪ G\| over all queries |
| P@50 | fraction of queries with J ≥ 0.5 |
| P@50–95 | mean of P@τ for τ = 0.50, 0.55, …, 0.95 |

The script writes `metrics.json` and `per_query.jsonl` (and with
`--save_masks`, the predicted masks).

## Training

### Data

Training uses the A2A-Bench training pool (see the
[A2A-Bench training release](../A2A-Bench#download)). After unpacking,
`A2A-Training/A2A-Bench-training-pool/train.jsonl` has one record per image and
functional part, with paths relative to the manifest directory:

```json
{"image_path": "../assets/.../img.jpg", "mask_path": "../assets/.../mask.png",
 "instance_mask_paths": ["../assets/.../inst0.png"],
 "object_name": "mug", "part_name": "handle", "part_phrase": "handle of the mug",
 "affordance": "grasp", "tasks": ["pick up the mug", "..."], "source": "...", "split": "train"}
```

`instance_mask_paths` is optional. Convert the manifest to a COCO-style JSON
(the format read by the SAM3-I data pipeline):

```bash
python scripts/prepare_training_data.py \
    --manifest data/A2A-Training/A2A-Bench-training-pool/train.jsonl \
    --output data/a2a_train/a2a_grounding_train.json
```

Each record becomes one image with
`text_inst_input = {"concept": [object_name], "simple_query": [part_phrase], "complex_query": tasks}`
and one RLE annotation per instance mask (the union mask when no instance masks
are listed). Records without tasks, with empty masks or with a mask/image size
mismatch are skipped and counted. `--sources` restricts the data sources and
`--limit` takes the first N records.

### Stages

Only the adapters and visual prompts are trained; the SAM3 backbone stays frozen.
The visual prompts act on the task route only, so they receive gradients in
Stages II and III.

```bash
COMMON="paths.train_json=data/a2a_train/a2a_grounding_train.json paths.image_root=data/A2A-Training"

# Stage I: oracle route (ORPS), from base SAM3
python scripts/train.py -c a2a_stage1_orps --num-gpus 8 $COMMON \
    paths.sam3_checkpoint=checkpoints/sam3/sam3.pt

# Stage II: task route (TRPS), from Stage I
python scripts/train.py -c a2a_stage2_trps --num-gpus 8 $COMMON \
    paths.init_checkpoint=outputs/a2a_grounding/stage1_orps/checkpoints/checkpoint.pt

# Stage III: joint, from Stage II
python scripts/train.py -c a2a_stage3_joint --num-gpus 8 $COMMON \
    paths.init_checkpoint=outputs/a2a_grounding/stage2_trps/checkpoints/checkpoint.pt
```

Outputs go to `outputs/a2a_grounding/<run_name>/` (override with
`paths.experiment_log_dir=...`): `config_resolved.yaml`, TensorBoard logs and
`checkpoints/checkpoint.pt` (written every epoch, includes optimizer state; load
it with `build_a2a_grounding_model` like the released file). `--max-steps N`
stops after N optimizer steps for a quick check, and `--print-config` prints the
resolved config. Any config value can be overridden on the command line, e.g.
`scratch.max_epochs=4 scratch.num_images=1000`.

### Hyperparameters

The paper specifies the model, the losses and the three stages but no learning
rates or epoch counts for the grounding model. The configs use:

| | Stage I (`1_1`) | Stage II (`1_2`) | Stage III (`3`) |
|---|---|---|---|
| Queries | `simple_query` (part description) | `complex_query` (task) | both, paired |
| Init | base SAM3 | Stage I; bridge adapter copied from the O-adapter, T-adapter zero | Stage II |
| `lr_scale` | 12.8 | 12.8 | 3.2 |
| Warmup / cooldown (optimizer steps) | 3 / 3 | 3 / 3 | 1 / 1 |
| Epochs | 8 | 8 | 6 |
| Extra losses | – | – | λ_KL = 0.001, λ_task = 1.0 |
| Source | SAM3-I default | SAM3-I default | released checkpoint metadata and saved optimizer state |

Shared settings (SAM3-I defaults): AdamW, weight decay 0.1, base learning rates
8e-4 (transformer, adapters, prompts), 2.5e-4 (vision) and 5e-5 (language),
each multiplied by `lr_scale`; layer-wise decay 0.9 on the vision trunk;
inverse-square-root schedule with timescale 3 (SAM3-I's
`InverseSquareRootParamScheduler`; warmup, cooldown and timescale are counted
in optimizer steps); gradient clipping at 0.1; bf16
autocast; batch size 1 per GPU; 1008 × 1008 input.

Loss (SAM3-I's `Sam3LossWrapper`): the SAM3 detection and segmentation loss on
each route (Hungarian matching with one-to-many auxiliary matching;
classification and presence BCE, L1 + GIoU box, focal + Dice mask, and a
semantic-segmentation term), plus in Stage III

* a bidirectional KL term between the oracle and task routes' spatial
  distributions (softmax over pixels of the semantic-segmentation logits); in
  each direction the target distribution is detached, and the two directions are
  averaged;
* a disagreement-weighted mask term: per-pixel mask loss against the
  ground-truth union, weighted by the Jensen–Shannon divergence between the two
  routes, applied to both routes and averaged.

SAM3-I's InfoNCE and margin losses are disabled (the released checkpoint has no
parameters for them).

## Reconstruction notes

What the released checkpoint pins down:

* every parameter name and shape, including `local_affordance_prompt.*`
  (patch projection, visual conv net, task bias and gate, prompt LayerNorm,
  shared and 32 per-layer MLPs, 32 layer scales);
* which ViT blocks receive prompts: the layer scales are non-zero only for
  blocks 21–31 (blocks 0–20 are exactly zero and their per-layer MLPs are at
  initialisation), so prompts are injected into blocks 21–31;
* that the pixel-decoder adapters (`segmentation_head.pixel_decoder.adapter*`)
  were trained along the routed path;
* the Stage III schedule (see the table above).

What the original policy code (which ran the original model as a frozen
encoder) shows about the prompt interface:

* the prompts are computed from the preprocessed input image (the same tensor
  the ViT receives) and the instruction vector pooled from the text-encoder
  output with its padding mask, and are handed to the ViT trunk as one prompt
  per layer, scaled by the per-layer `layer_scales`;
* the prompt path is active only for `text_type` 3 or 4 (task route), so the
  oracle route runs without prompts. This release does the same.

What it does not pin down, and the choice made here:

| Detail | Default | Alternatives |
|---|---|---|
| Prompt added before or after each ViT block | after (`prompt_inject=post`) | `pre` |
| Activation in the visual conv net / per-layer MLPs | GELU / GELU | ReLU, identity (`visual_act`, `layer_act`) |
| Text pooling for z | mean over non-padding tokens | – |

`scripts/infer.py` and `scripts/evaluate.py` expose `--prompt_inject` and
`--no_visual_prompt` (adapters only) so these choices can be checked on your
data.

Other caveats:

* The exact training subset and GPU count of the original Stage III run are not
  recorded; the saved state implies 88 optimizer steps per epoch.
* For data sources without instance masks, the union mask is used as a single
  instance.
* Stage I and II settings are SAM3-I's defaults, not values recovered from A2A
  checkpoints.

## License

Code in this directory is released under the [MIT License](../LICENSE), except the parts of
`a2a_grounding/model.py` adapted from SAM3, which stay under the SAM License. The released
`A2A-GroundingModel.pt` contains SAM3 weights and is distributed under the
[SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). SAM3-I, SAM3 and
the SAM3 weights keep their original terms (see
[`third_party/README.md`](third_party/README.md)); third-party datasets in the
training pool keep theirs.
