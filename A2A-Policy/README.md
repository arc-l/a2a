# A2A-Policy

Training, evaluation and deployment code for **A2A-Policy**, the visuomotor
policy of Affordance2Action. The frozen
[A2A-GroundingModel](../A2A-GroundingModel) grounds the task instruction in
every frame, and the policy uses it in one of two ways:

| Variant | `--obs_mode` | Visual encoder | How the grounding prior enters the policy |
|---|---|---|---|
| DP-RGB (baseline) | `rgb` | DINOv2 | not used |
| UAD-DP (baseline) | `explicit` | DINOv2 | UAD heatmap mask (`--mask_source uad`) as a colored overlay on the RGB frames |
| **A2A-Explicit** | `explicit` | DINOv2 | top-1 A2A-GroundingModel mask as a colored overlay on the RGB frames |
| **A2A-Implicit** | `implicit` | A2A-GroundingModel | its multi-scale FPN features, average-pooled inside its own top-1 mask |

All variants share the fusion Transformer and the action head:

- **rgb / explicit**: a frozen DINOv2 ViT-L/14 (registers) encodes each of the
  two cameras at 448×448 and each image is pooled to 4×4 tokens; a frozen
  MiniLM-L6-v2 embeds the instruction.
- **implicit**: the frozen A2A-GroundingModel is the visual-text encoder. Each
  frame is processed at 336×336 (simulation) or 448×448 (robot) on the task
  route, with the instruction as the query, so the text-conditioned visual
  prompts shape the image features. The highest-scoring predicted instance is
  selected and its mask thresholded (instance score ≥ 0.7, mask probability
  > 0.5). Each of the three FPN scales is averaged inside that mask
  (affordance-guided pooling, following Afford-VLA), giving one region token
  per frame, camera and scale; a per-scale linear layer projects it to the
  policy width. A frame whose top-1 score is below the threshold gives zero
  region features. The instruction enters as the pooled and the per-token text
  features of the same model's adapted text encoder.
- The robot state forms its own tokens. A 4-layer Transformer (width 1024, 8
  heads, feed-forward 2048) fuses all tokens with a learned `<ACT>` token, and
  only the `<ACT>` output conditions the action head.
- **Action head**: a Diffusion Policy-style denoiser (Transformer decoder, depth
  6, width 768, causal self-attention over the 16 action tokens, cross-attention
  to the timestep and `<ACT>` embeddings) that predicts the noise of a
  normalized 16-step action chunk. Training uses a 100-step DDPM schedule
  (squared-cosine betas); sampling uses 8 DDIM steps.

DINOv2, MiniLM and A2A-GroundingModel stay frozen and are not stored in policy
checkpoints. No policy weights are distributed. Train them with the commands
below.

## Layout

```
A2A-Policy/
├── a2a_policy/
│   ├── model.py          # A2APolicy: encoders, overlay, affordance-guided pooling, token fusion
│   ├── head.py           # Diffusion Policy-style head (DDPM training, DDIM sampling via diffusers)
│   ├── dataset.py        # zarr window dataset + action normalizer
│   ├── grounding.py      # mask providers for explicit mode: A2A-GroundingModel (top-1) and UAD
│   └── checkpoint.py     # build / save / load policies
├── scripts/
│   ├── convert_libero_to_zarr.py        # LIBERO HDF5 demos -> zarr
│   ├── convert_phased_demos_to_zarr.py  # phase-segmented Piper demos -> zarr
│   ├── precompute_masks.py              # per-frame training masks (explicit mode)
│   ├── train.py                         # training (single GPU or torchrun DDP)
│   └── eval_libero.py                   # closed-loop LIBERO evaluation
├── deployment/
│   ├── policy_server.py      # ZMQ inference server (GPU machine)
│   ├── piper_client.py       # robot-side client: RealSense cameras + AgileX Piper
│   └── piper_joint_utils.py  # Piper raw <-> normalized joint conversion
├── tests/smoke_test.py   # synthetic end-to-end check (train 2 steps, reload, sample)
└── requirements.txt
```

## Installation

```bash
conda create -n a2a-policy python=3.10 -y
conda activate a2a-policy
# Install PyTorch for your CUDA version (https://pytorch.org), then:
pip install -r requirements.txt
```

DINOv2 is fetched through `torch.hub` (`facebookresearch/dinov2`) on first use,
and MiniLM is fetched from the Hugging Face Hub
(`sentence-transformers/all-MiniLM-L6-v2`). The diffusion schedulers come from
`diffusers`. Training and sampling use CUDA.

**A2A-GroundingModel** (A2A-Explicit masks and A2A-Implicit features). Install
its dependencies as described in [A2A-GroundingModel](../A2A-GroundingModel)
(it imports components of the SAM3-I code base, cloned at a pinned commit and
importable as `sam3`) and download `A2A-GroundingModel.pt`. The policy code
imports the `a2a_grounding` package from `../A2A-GroundingModel` (or from
`PYTHONPATH`) and loads the checkpoint strictly, including its visual-prompt
weights. Every script that needs the model takes `--grounding_checkpoint`.

**UAD masks** (UAD-DP baseline only). Clone the UAD code base and use a trained
UAD model. The scripts import `model.network.Conv2DFiLMNet` from it:

```bash
git clone https://github.com/TangYihe/unsup-affordance third_party/unsup-affordance
```

**LIBERO** (simulation evaluation). Follow the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) install
instructions and download its datasets.

**Robot PC** (Piper client only): `pyrealsense2`, `piper_sdk`, `pyzmq`,
`opencv-python`, `numpy`.

## Data preparation

Every dataset is a directory containing `replay_buffer.zarr`, laid out
episode-wise:

- `data/camera_0` and `data/camera_1`: uint8 RGB
- `data/observation_state`
- `data/action`
- `data/task_id`
- `meta/episode_ends`

It also contains a `metadata.json`. The `phase_slots` entry there maps each
`task_id` to its `instruction` and `grounding_prompt`. Masks go to a sibling
`replay_buffer_affordance_masks.zarr`, which holds `masks` (N, 2, H, W) uint8
in {0, 255} and `scores` (N, 2).

**LIBERO-Object** (50 demonstrations per task, two 128×128 cameras, 8-D state:
seven joints plus the gripper-open flag, 7-D actions):

```bash
python scripts/convert_libero_to_zarr.py --src /path/to/LIBERO/datasets \
    --suite libero_object --out data/libero_object
```

**AgileX Piper**. The input is phase-segmented teleoperation recordings in a
LeRobot-style layout; the expected format is in the script's docstring. A task
config lists one instruction per phase, for example:

```json
{
  "cup": {"phased_root": "/path/to/cup_phased",
          "instructions": ["pick the cup", "place the cup on the coaster"]},
  "phone": {"phased_root": "/path/to/phone_phased",
            "instructions": ["pick the phone", "place the phone on the phone stand"]}
}
```

```bash
python scripts/convert_phased_demos_to_zarr.py --task_config piper_tasks.json \
    --output data/piper --image_size 320x240
```

Each (task, phase) pair becomes one instruction slot. States and actions are
normalized Piper joints (see `deployment/piper_joint_utils.py`).

**Training masks** (explicit mode) come from the same frozen model and the
same settings used at test time:

```bash
# A2A-GroundingModel (A2A-Explicit)
python scripts/precompute_masks.py --zarr data/libero_object --source grounding \
    --grounding_checkpoint checkpoints/A2A-GroundingModel.pt

# UAD (UAD-DP)
python scripts/precompute_masks.py --zarr data/libero_object --source uad \
    --uad_repo third_party/unsup-affordance --uad_config <uad.yaml> --uad_checkpoint <uad.pth> \
    --out_name replay_buffer_uad_masks.zarr
```

The grounding model runs at 1008×1008 on the task route with the task
instruction as the query (`--prompt_source instruction`, the default). Only its
highest-scoring instance (top-1) is kept, and only if that score is at least
`--score_threshold` (default 0.7); otherwise the mask is empty and the frame
is left unchanged. UAD heatmaps are binarized at `--uad_mask_threshold`
(default 0.1). The settings are stored as attributes of the mask zarr, so pass
the same values to evaluation and deployment.

A2A-Implicit needs no precomputed masks: it runs the grounding model online,
inside the policy, on every training and test frame (the model is frozen, so
training and deployment see the same features).

## Training

LIBERO-Object; the defaults are the paper's settings (30 epochs, AdamW, lr
1e-4, per-GPU batch 16, 100 DDPM steps, 8 DDIM steps for validation sampling):

```bash
COMMON="--zarr data/libero_object --state_dim 8 --camera0_crop_right_ratio 0"

python scripts/train.py $COMMON --obs_mode rgb      --out_dir runs/dp_rgb
python scripts/train.py $COMMON --obs_mode explicit --out_dir runs/a2a_explicit
python scripts/train.py $COMMON --obs_mode implicit --out_dir runs/a2a_implicit \
    --grounding_checkpoint checkpoints/A2A-GroundingModel.pt --grounding_resolution 336
python scripts/train.py $COMMON --obs_mode explicit --out_dir runs/uad_dp \
    --mask_zarr replay_buffer_uad_masks.zarr --mask_source uad
```

Implicit training runs the 7 GB grounding model forward on every frame (two
frames × two cameras per sample), so it is slower and needs more GPU memory
than the DINOv2 variants. For multi-GPU training use
`torchrun --nproc_per_node <N> scripts/train.py ...`; `--per_gpu_batch` is per
process. Each run writes the following to `--out_dir`:

- `args.json`
- `action_normalizer.json`
- `checkpoint_best_val.pt` (lowest validation MSE of sampled, normalized action chunks)
- periodic `checkpoint_step*.pt`
- `checkpoint_final.pt`

The checkpoints hold only the trainable weights (about 97M parameters, 62M of
them in the action head), the AdamW state, the normalizer and the training
arguments (including the grounding checkpoint path and thresholds), about
1.2 GB each; `--max_keep_ckpts` bounds the rolling ones. Use `--resume` to
continue a run.

Piper: one policy across all tasks and phases. Each run uses the head and wrist
cameras at 320×240 and a 7-D state; implicit runs the grounding model at
448×448:

```bash
python scripts/train.py --zarr data/piper --obs_mode explicit --out_dir runs/piper_explicit \
    --state_dim 7 --camera0_crop_right_ratio 0.2
python scripts/train.py --zarr data/piper --obs_mode implicit --out_dir runs/piper_implicit \
    --state_dim 7 --camera0_crop_right_ratio 0.2 \
    --grounding_checkpoint checkpoints/A2A-GroundingModel.pt --grounding_resolution 448
```

## LIBERO evaluation

```bash
MUJOCO_GL=egl python scripts/eval_libero.py \
    --checkpoint runs/a2a_explicit/checkpoint_final.pt \
    --zarr_root data/libero_object --suite libero_object \
    --episodes 50 --max_steps 400 --replan_every 8 \
    --grounding_checkpoint checkpoints/A2A-GroundingModel.pt \
    --output_json runs/a2a_explicit/eval_libero_object.json \
    --video_dir runs/a2a_explicit/videos      # optional
```

For explicit checkpoints the masks are recomputed online on every observed
frame with the checkpoint's mask source and the mask options given here (for
UAD-DP, pass the `--uad_*` options). Implicit checkpoints run the grounding
model inside the policy with the resolution and thresholds stored in the
checkpoint; `--grounding_checkpoint` only overrides the stored path. Sampling
uses the checkpoint's DDIM step count (8) unless `--num_inference_steps` is
given. Episode `k` starts from LIBERO init state `k mod 50`, and success is
LIBERO's `done` signal. The JSON lists per-episode outcomes and per-task rates.

## Real robot (AgileX Piper)

The policy runs on a GPU machine behind a ZMQ server. The robot PC captures the
head (`camera_0`) and wrist (`camera_1`) RealSense streams and the joint state.
It sends them with the current instruction and executes the returned
joint-space chunk.

```bash
# GPU machine
python deployment/policy_server.py --checkpoint runs/piper_explicit/checkpoint_final.pt \
    --bind tcp://0.0.0.0:5556 --grounding_checkpoint checkpoints/A2A-GroundingModel.pt

# Robot PC
python deployment/piper_client.py --server tcp://<gpu-machine>:5556 \
    --task_stage_1 "pick the cup" --task_stage_2 "place the cup on the coaster" \
    --camera0_serial <head-serial> --camera1_serial <wrist-serial> \
    --can_name can0 --chunk_steps 8
```

- The server crops the right `camera0_crop_right_ratio` of the head image, as
  in training, and resizes frames to 320×240. It keeps a two-frame history per
  `session_id`.
- Explicit mode: the grounding query is the request's `mask_prompt` if one is
  given, and otherwise the task instruction. Implicit mode always uses the task
  instruction.
- The client runs at 5 Hz by default. With `--chunk_steps 8` (the default) it
  executes 8 of the 16 predicted actions before requesting a new chunk; 0
  executes the whole chunk.
- Between chunks the operator presses Enter to execute, `1`/`2` to switch the
  instruction to the other phase, or `q` to quit. `--no_confirm` skips the
  prompt.
- `--dry_run` prints joint commands without moving the arm.
- Check the joint calibration ranges in `piper_joint_utils.py` against your
  arm before running.

## Smoke test

```bash
python tests/smoke_test.py --work_dir /tmp/a2a_policy_smoke \
    --grounding_checkpoint checkpoints/A2A-GroundingModel.pt   # optional
```

The smoke test builds a synthetic dataset, then for `rgb` and `explicit` (and
for `implicit` when `--grounding_checkpoint` is given) trains a small model for
two steps, reloads it and samples one chunk. It also runs implicit mode with a
small stand-in for the grounding model to check the masked pooling without the
checkpoint. It needs one GPU (about 10 GB with the real grounding model) and
checks the plumbing only, not policy quality.

## Configuration

Defaults of `scripts/train.py`; they match the settings reported in the paper
where the paper gives one ("—": not reported).

| Option | Default | Paper | Meaning |
|---|---|---|---|
| `--obs_mode` | (required) | | `rgb`, `explicit` or `implicit` |
| `--t_obs` | 2 | 2 | observation history (frames) |
| `--horizon` | 16 | 16 | action chunk length |
| `--action_dim` | 7 | 7 | |
| `--state_dim` | 7 | — | use 8 for LIBERO (the converter's state) |
| `--camera0_crop_right_ratio` | 0.2 | — | right crop of camera_0; 0 for LIBERO |
| `--dino_model` | `dinov2_vitl14_reg` | DINOv2 | frozen image encoder (rgb / explicit) |
| `--dino_input_resolution` | 448 | 448 | rgb / explicit |
| `--pool_size` | 4 | — | rgb / explicit: image tokens per camera = pool_size² |
| `--overlay_alpha` / `--overlay_color` | 0.5 / `1,0,0` | — | explicit overlay opacity and color |
| `--grounding_checkpoint` | | | implicit: A2A-GroundingModel checkpoint |
| `--grounding_resolution` | 336 | 336 sim / 448 robot | implicit: grounding-model input size |
| `--score_threshold` | 0.7 | 0.7 | implicit: minimum top-1 instance score for a non-empty mask |
| `--mask_threshold` | 0.5 | — | implicit: binarization of the top-1 mask probability |
| `--d_model` / `--n_encoder_layers` / `--n_heads` / `--dim_feedforward` | 1024 / 4 / 8 / 2048 | same | fusion Transformer |
| `--head_depth` / `--head_width` | 6 / 768 | 6 / 768 | diffusion head (Transformer denoiser) |
| `--num_train_timesteps` | 100 | 100 | DDPM noise-schedule steps |
| `--num_inference_steps` | 8 | 8 | DDIM sampling steps (validation and test default) |
| `--epochs` | 30 | 30 (LIBERO) | |
| `--lr` / `--weight_decay` | 1e-4 / 1e-2 | 1e-4 / — | AdamW, linear warmup then cosine decay |
| `--warmup_steps` | 1000 | — | |
| `--per_gpu_batch` | 16 | 16 | |
| `--grad_clip` | 3.0 | — | |
| `--val_ratio` | 0.05 | — | per-task held-out episodes for validation loss |

Mask options for explicit mode (`precompute_masks.py`, `eval_libero.py`,
`policy_server.py`):

| Option | Default | Paper | Meaning |
|---|---|---|---|
| `--detection_threshold` | 0.5 | — | grounding-model instance detection threshold |
| `--score_threshold` | 0.7 | 0.7 | minimum top-1 instance score for a non-empty mask |
| `--uad_mask_threshold` | 0.1 | 0.1 | binarization of the UAD heatmap |
| `--prompt_source` | `instruction` | task instruction | grounding query per task (not used by the server) |

Test-time options: `--num_inference_steps` (default: the checkpoint's value, 8)
and `--replan_every` (default 8; `--chunk_steps` on the robot client).

## Notes

- The overlay threshold (0.7) is applied to the top-1 instance score:
  a mask is drawn only when the grounding model is at least that confident.
  Instance masks themselves are binarized at probability 0.5.
- DDIM sampling is deterministic given the initial noise draw (eta = 0) and
  clips the predicted clean chunk to [-1, 1] at every step.
- Masks recomputed on different GPUs or with different batch composition can
  differ slightly from the stored training masks, because the grounding model
  runs in bfloat16. Occasionally a different top-1 instance is selected.

## License

Code in this directory is released under the [MIT License](../LICENSE).
Upstream models and datasets retain their original terms.
