#!/bin/bash
# ============================================================================
# A2A-AffordGen — Evaluate a FULL-finetuned AffordGen annotator
# ----------------------------------------------------------------------------
# Runs the AffordGen VLM + SAM3 interactive-click loop over a validation
# manifest and reports IoU vs. ground-truth masks. See ../README.md.
#
# Usage:
#   CKPT=/path/to/checkpoint-XXXX bash run_infer_affordgen_full.sh
#   CKPT=... N_IMAGES=1167 CUDA_VISIBLE_DEVICES=0 bash run_infer_affordgen_full.sh
# ============================================================================
set -e
cd "$(dirname "$0")"

CONDA_ENV=${CONDA_ENV:-affordance}
CKPT=${CKPT:?set CKPT=/path/to/your/full-finetune/checkpoint-XXXX}
SAM3_CKPT=${SAM3_CKPT:-models/sam3/sam3.pt}
MANIFEST=${MANIFEST:-data/affordance/train_and_val/val_set/val_manifest.jsonl}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
conda run -n "$CONDA_ENV" --no-capture-output python infer_affordgen.py \
    --ckpt "$CKPT" \
    --sam3 "$SAM3_CKPT" \
    --manifest "$MANIFEST" \
    --n_images ${N_IMAGES:-100} \
    --max_steps ${MAX_STEPS:-8} \
    --stop_rule ${STOP_RULE:-predicted} \
    --delta_min ${DELTA_MIN:-0.0} \
    --tau_iou ${TAU_IOU:-0.95} \
    --stop_iou ${STOP_IOU:-0.97} \
    --gpu 0
