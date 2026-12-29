#!/bin/bash
# ============================================================================
# A2A-AffordGen — Multi-instance affordance generation (MAG) on a manifest
# ----------------------------------------------------------------------------
# Runs mag/infer_mag.py on a JSONL manifest. The main MAG parameters are
# exposed as environment variables; the values below are the defaults of
# infer_mag.py (see ../README.md, section 4, "Main parameters").
# Run from the A2A-AffordGen folder.
#
# Usage:
#   CKPT=/path/to/lora/checkpoint-XXXX MANIFEST=scenes.jsonl OUT_DIR=runs/mag \
#       bash mag/run_infer_mag.sh
#   # change a parameter:
#   TAU=0.7 BOX_THRESH=0.30 CKPT=... MANIFEST=... bash mag/run_infer_mag.sh
# Any further arguments are passed through to infer_mag.py.
# ============================================================================
set -e

CONDA_ENV=${CONDA_ENV:-affordance}
CKPT=${CKPT:?set CKPT=/path/to/your/lora/checkpoint-XXXX}
MANIFEST=${MANIFEST:?set MANIFEST=/path/to/scenes.jsonl}
SAM3_CKPT=${SAM3_CKPT:-models/sam3/sam3.pt}
GD_MODEL_ID=${GD_MODEL_ID:-IDEA-Research/grounding-dino-base}
OUT_DIR=${OUT_DIR:-runs/mag}

# --- routing --------------------------------------------------------------
ROUTING=${ROUTING:-paper}                     # paper | sam3_first
SAM3_CANDIDATE_THRESH=${SAM3_CANDIDATE_THRESH:-0.5}   # min SAM3 text score of a candidate
TAU=${TAU:-0.6}                               # direct accept if SAM3 score >= TAU
BOX_THRESH=${BOX_THRESH:-0.25}                # Grounding DINO box threshold
TEXT_THRESH=${TEXT_THRESH:-0.20}              # Grounding DINO text threshold
MATCH_METRIC=${MATCH_METRIC:-containment}     # containment | iou
MATCH_THRESH=${MATCH_THRESH:-0.5}             # min candidate-to-box matching score
# --- seeded refinement / SAG ---------------------------------------------
DILATE_KERNEL=${DILATE_KERNEL:-51}            # gray mask-out kernel K (pixels); 0 = exactly at the seed edge
DELTA_MIN=${DELTA_MIN:-0.0}                   # SAG stops before a click with predicted gain < DELTA_MIN
TAU_IOU=${TAU_IOU:-0.95}                      # SAG stops after a click with predicted IoU > TAU_IOU
MAX_STEPS=${MAX_STEPS:-8}                     # click cap (paper: eight clicks)

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
conda run -n "$CONDA_ENV" --no-capture-output python "$(dirname "$0")/infer_mag.py" \
    --ckpt "$CKPT" \
    --sam3 "$SAM3_CKPT" \
    --gd_model_id "$GD_MODEL_ID" \
    --manifest "$MANIFEST" \
    --out_dir "$OUT_DIR" \
    --routing "$ROUTING" \
    --sam3_candidate_thresh "$SAM3_CANDIDATE_THRESH" \
    --tau "$TAU" \
    --box_thresh "$BOX_THRESH" \
    --text_thresh "$TEXT_THRESH" \
    --match_metric "$MATCH_METRIC" \
    --match_thresh "$MATCH_THRESH" \
    --dilate_kernel "$DILATE_KERNEL" \
    --delta_min "$DELTA_MIN" \
    --tau_iou "$TAU_IOU" \
    --max_steps "$MAX_STEPS" \
    --gpu 0 \
    "$@"
