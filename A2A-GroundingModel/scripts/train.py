#!/usr/bin/env python3
"""Train A2A-GroundingModel with SAM3-I's trainer.

Composes a config from ``configs/`` (Hydra), then hands it to SAM3-I's
single-node launcher (``sam3.train.train.single_node_runner``), which spawns one
process per GPU and runs ``sam3.train.trainer.Trainer``. The model target is
``a2a_grounding.model.build_a2a_grounding_model``.

Stages (paper: Stage I ORPS, Stage II TRPS, Stage III joint):
    python scripts/train.py -c a2a_stage1_orps  paths.sam3_checkpoint=sam3.pt ...
    python scripts/train.py -c a2a_stage2_trps  paths.init_checkpoint=<stage1>/checkpoints/checkpoint.pt ...
    python scripts/train.py -c a2a_stage3_joint paths.init_checkpoint=<stage2>/checkpoints/checkpoint.pt ...
Common overrides:
    paths.train_json=data/a2a_train/a2a_grounding_train.json paths.image_root=data/A2A-Training
    paths.experiment_log_dir=outputs/run1 --num-gpus 8
Use ``--max-steps N`` for a short smoke run (stops after N optimizer steps).
"""

import argparse
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, "configs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True, help="config name in configs/ (without .yaml)")
    ap.add_argument("--num-gpus", type=int, default=1, help="GPUs on this node")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="stop after this many optimizer steps (smoke test); the schedule is unchanged")
    ap.add_argument("--print-config", action="store_true", help="print the resolved config and exit")
    ap.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. paths.train_json=...")
    args = ap.parse_args()

    # Spawned workers must import a2a_grounding as well.
    os.environ["PYTHONPATH"] = os.pathsep.join([REPO] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    sys.path.insert(0, REPO)

    from hydra import compose, initialize_config_dir
    from iopath.common.file_io import g_pathmgr
    from omegaconf import OmegaConf
    from sam3.train.train import single_node_runner
    from sam3.train.utils.train_utils import makedir, register_omegaconf_resolvers

    register_omegaconf_resolvers()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.2"):
        cfg = compose(config_name=args.config, overrides=args.overrides)
    cfg.launcher.gpus_per_node = args.num_gpus
    cfg.launcher.num_nodes = 1
    if args.max_steps is not None:
        os.environ["A2A_MAX_TRAIN_STEPS"] = str(args.max_steps)
        cfg.trainer._target_ = "a2a_grounding.train_utils.StepLimitedTrainer"

    if args.print_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    log_dir = cfg.launcher.experiment_log_dir
    makedir(log_dir)
    with g_pathmgr.open(os.path.join(log_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))
    with g_pathmgr.open(os.path.join(log_dir, "config_resolved.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    single_node_runner(cfg, random.randint(*cfg.submitit.port_range))


if __name__ == "__main__":
    main()
