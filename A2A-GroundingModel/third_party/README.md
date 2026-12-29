# Third-party dependencies (not bundled)

A2A-GroundingModel is a thin layer on top of SAM3-I. This repository does not
include SAM3 or SAM3-I source code; clone it as described below. `third_party/`
is gitignored apart from this file, so a clone placed here is never committed.

| Dependency | Version | How to get it | Used for |
|---|---|---|---|
| **SAM3-I** | commit `5656d47bef4f48f9b1952b2a30cde9594b3f7d39` | `git clone https://github.com/debby-0527/SAM3-I` | model components, data pipeline, losses, trainer (`import sam3`) |
| **SAM3 base weights** | `sam3.pt` | Hugging Face `facebook/sam3` (gated: accept the license on the model page first) | stage-1 initialisation only; not needed for inference with the released checkpoint |
| PyTorch | 2.x with CUDA | <https://pytorch.org> | everything |

## SAM3-I

```bash
git clone https://github.com/debby-0527/SAM3-I third_party/SAM3-I
git -C third_party/SAM3-I checkout 5656d47bef4f48f9b1952b2a30cde9594b3f7d39
```

The Python package lives in the `sam3/` subdirectory of that repository. Either
install it in editable mode:

```bash
pip install -e third_party/SAM3-I/sam3
```

or put it on the path without installing:

```bash
export PYTHONPATH=$PWD/third_party/SAM3-I/sam3:$PYTHONPATH
```

Check that the right copy is picked up (an upstream `sam3` from
facebookresearch/sam3 installed in the same environment would shadow it):

```bash
python -c "import sam3, sam3.model_builder as mb; print(sam3.__file__); assert hasattr(mb, 'TRAINABLE_KEYWORDS')"
```

SAM3-I builds on Meta's SAM3; its packaging metadata declares the MIT license and
its repository has no separate LICENSE file. SAM3 model weights are distributed by
Meta under the SAM License. Both keep their original terms.

## SAM3 base weights (training only)

```bash
pip install -U huggingface_hub
huggingface-cli login           # after accepting the license on huggingface.co/facebook/sam3
huggingface-cli download facebook/sam3 sam3.pt --local-dir checkpoints/sam3
```

Pass the file as `paths.sam3_checkpoint=checkpoints/sam3/sam3.pt` to stage 1.
