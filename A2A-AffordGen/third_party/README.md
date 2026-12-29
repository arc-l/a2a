# Third-party dependencies (not bundled)

A2A-AffordGen depends on a couple of external repositories. To keep this
repository free of other projects' source code, we **do not vendor them** — get
them as follows. They are gitignored so cloned code is never committed here.

| Dependency | How to get it | Used by |
|---|---|---|
| PyTorch · ms-swift · vLLM | `pip` (see [`../requirements.txt`](../requirements.txt) + README) | training / inference / labeler server |
| **SimpleClick** | `git clone https://github.com/uncbiag/SimpleClick third_party/SimpleClick` (MIT) | `data_process/gen_object_crop_traj.py` — the `Clicker` used to derive click trajectories |
| **Grounding DINO** | `transformers` (`AutoModelForZeroShotObjectDetection`); weights `IDEA-Research/grounding-dino-base` from the Hugging Face Hub (Apache-2.0) | `mag/infer_mag.py` — object boxes for multi-instance generation |
| **sam3** (SAM3) | clone <https://github.com/facebookresearch/sam3>, then `pip install -e /path/to/sam3` | the frozen click→mask backend (`import sam3`); also needs the SAM3 checkpoint `models/sam3/sam3.pt` |

## SimpleClick

```bash
git clone https://github.com/uncbiag/SimpleClick third_party/SimpleClick
```

`gen_object_crop_traj.py` adds `third_party/SimpleClick` to `sys.path`, so after
cloning, `from isegm.inference.clicker import Clicker` resolves. Only the
`Clicker` class is used. Upstream: <https://github.com/uncbiag/SimpleClick> (MIT).

## sam3 (SAM3)

Provides `sam3.model_builder` and `sam3.model.sam3_image_processor`. Install it
into the environment with `pip install -e /path/to/sam3` from a clone of upstream
SAM3 (<https://github.com/facebookresearch/sam3>), so that every script can
`import sam3`. `data_process/gen_object_crop_traj.py` also finds a
clone placed at `A2A-AffordGen/sam3/` (gitignored). You also need the SAM3
checkpoint at `models/sam3/sam3.pt`.
