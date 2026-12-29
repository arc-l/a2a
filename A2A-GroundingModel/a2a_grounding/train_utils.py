"""Small training helpers on top of SAM3-I's Trainer."""

import logging
import os

from sam3.train.trainer import Trainer


class _StopTraining(Exception):
    pass


class StepLimitedTrainer(Trainer):
    """SAM3-I Trainer that stops after ``A2A_MAX_TRAIN_STEPS`` optimizer steps.

    Meant for smoke tests (``scripts/train.py --max-steps N``). The learning-rate
    schedule still assumes the full configured run. Set ``A2A_SAVE_ON_STOP=1``
    to write a checkpoint when stopping.
    """

    def _run_step(self, *args, **kwargs):
        out = super()._run_step(*args, **kwargs)
        limit = int(os.environ.get("A2A_MAX_TRAIN_STEPS", "0"))
        if limit and self.steps["train"] >= limit:
            raise _StopTraining()
        return out

    def run(self):
        try:
            super().run()
        except _StopTraining:
            logging.info("Stopping after %d training steps (A2A_MAX_TRAIN_STEPS)", self.steps["train"])
            if os.environ.get("A2A_SAVE_ON_STOP") == "1":
                self.save_checkpoint(self.epoch + 1)
