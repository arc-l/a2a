<h1 align="center">Affordance2Action (A2A)</h1>
<p align="center"><b>Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation</b></p>

<p align="center">
  <a href="https://arc-l.github.io/a2a/"><img src="https://img.shields.io/badge/Project-Page-1e3a8a"></a>
  <a href="https://ieeexplore.ieee.org/document/11849530"><img src="https://img.shields.io/badge/Paper-IEEE%20RA--L-16a34a"></a>
  <a href="https://arxiv.org/abs/2606.04172"><img src="https://img.shields.io/badge/arXiv-2606.04172-b31b1b"></a>
  <a href="https://huggingface.co/LitaoLiu"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data%20%26%20Models-ffcc4d"></a>
</p>

<p align="center">🎉 Accepted to <a href="https://doi.org/10.1109/LRA.2026.3764850"><b>IEEE Robotics and Automation Letters (RA-L)</b></a>! Will be presented at <b>ICRA 2027</b>.</p>

---

> ## 🚀 Code, data and weights
>
> - **Code** for [A2A-AffordGen](./A2A-AffordGen), [A2A-GroundingModel](./A2A-GroundingModel) and [A2A-Policy](./A2A-Policy).
> - **Data** on Hugging Face: [training data and evaluation sets](https://huggingface.co/datasets/LitaoLiu/a2a).
> - **Weights** on Hugging Face: [A2A-GroundingModel and the A2A-AffordGen LoRA adapter](https://huggingface.co/LitaoLiu/a2a).
>   A2A-Policy is released as training, evaluation and deployment code, without weights.

---

## About

**Affordance2Action (A2A)** is a benchmark-centered learning framework for scene-level,
task-conditioned part affordance grounding. Task-conditioned manipulation requires grounding
instructions to task-relevant functional parts rather than object categories — a setting that is
scene-dependent and often *one-to-many*: the same object may afford different interactions across
tasks, while a single task may correspond to multiple valid functional regions.

At its core is **A2A-Bench**, a manipulation-oriented benchmark that covers both single-region and
multi-region instruction correspondences in everyday scenes. To build it at scale, we develop
**A2A-AffordGen**, an agent-assisted annotation pipeline. A2A-Bench's supervision enables a
real-time grounding model (**A2A-GroundingModel**) and a manipulation policy (**A2A-Policy**).

- 🌐 **Project page:** https://arc-l.github.io/a2a/
- 📄 **Paper:** [IEEE RA-L](https://ieeexplore.ieee.org/document/11849530) · [arXiv](https://arxiv.org/abs/2606.04172) (full version with appendix)
- 🤗 **Hugging Face:** [data](https://huggingface.co/datasets/LitaoLiu/a2a) · [weights](https://huggingface.co/LitaoLiu/a2a)

## Components

| Component | Description | Link |
|---|---|---|
| **A2A-AffordGen** | Agent-assisted annotation pipeline | [Code](./A2A-AffordGen) |
| **A2A-Bench** | Scene-level, task-conditioned, one-to-many affordance benchmark | [Training data](./A2A-Bench#download) · [Evaluation sets](./A2A-Bench#evaluation-sets) |
| **A2A-GroundingModel** | Task-conditioned part grounding with adapters and text-conditioned visual prompts in frozen SAM3 | [Code and weights](./A2A-GroundingModel) |
| **A2A-Policy** | Manipulation policy guided by affordance priors | [Code](./A2A-Policy) |

## Downloads

Training data, evaluation sets and weights are hosted on Hugging Face (about 22.5 GB in total):

- [Training data and evaluation sets — `LitaoLiu/a2a` (dataset)](https://huggingface.co/datasets/LitaoLiu/a2a): all 9 training ZIPs, `fetch_images.py`, the evaluation ZIP, `SHA256SUMS` and extraction instructions.
- [Model weights — `LitaoLiu/a2a` (model)](https://huggingface.co/LitaoLiu/a2a): A2A-GroundingModel weights and configuration, the A2A-AffordGen LoRA adapter, and `SHA256SUMS`.

```bash
pip install -U huggingface_hub
hf download LitaoLiu/a2a --repo-type dataset --local-dir A2A-Bench   # training data and evaluation sets
hf download LitaoLiu/a2a --local-dir checkpoints                     # A2A-GroundingModel and A2A-AffordGen LoRA
cd A2A-Bench/train && sha256sum -c SHA256SUMS
```

| Artifact | Contents |
|---|---|
| `train/A2A-Training-assets-001-of-008.zip` through `008-of-008.zip`, plus `train/A2A-Training-metadata.zip` (dataset repo) | 43,179 grounding training records and 149,134 AffordGen training records; 174,497 shared image/mask assets |
| `eval/A2A-Bench-eval.zip` (dataset repo) | Evaluation sets SAG, MAG and TRPS: 200 queries each |
| `A2A-GroundingModel.pt` (model repo) | Fine-tuned grounding weights, with optimizer state removed |
| `A2A-AffordGen-LoRA/` (model repo) | LoRA adapter of the A2A-AffordGen click policy (base model Qwen3.5-9B) |
| `train/README.txt`, `SHA256SUMS` in each repo | Extraction instructions and file checksums |

The images from Objects365 and EgoObjects are not in these archives, because their terms do not
allow us to redistribute them. [`fetch_images.py`](./A2A-Bench#add-the-objects365-and-egoobjects-images)
downloads them from their original sources and completes the data.

Extract all 9 training ZIPs into the same directory; follow the
[training-data instructions](./A2A-Bench#download) to resolve the shared asset paths.
No policy weights are released; train A2A-Policy with the code in
[`A2A-Policy/`](./A2A-Policy).
Source dataset splits and third-party terms are retained; this release does not certify
image-level train/validation disjointness or assign a new license to upstream assets.

## License

- **Code** in this repository: [MIT](./LICENSE), except the parts of `A2A-GroundingModel/a2a_grounding/model.py` adapted from SAM3, which stay under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
- **Data**: our own annotations are CC BY 4.0. Much of the training data comes from other datasets, whose images and masks keep their original terms, some of them non-commercial. See [data sources and licensing](./A2A-Bench#data-sources-and-licensing).
- **A2A-GroundingModel weights** contain SAM3 weights and are distributed under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
- **A2A-AffordGen LoRA adapter**: CC BY 4.0. Its base model, Qwen3.5-9B, keeps its own license.

Third-party code, models and datasets keep their original terms.

## Acknowledgements

A2A builds on the work of others:

- **Models**: [SAM3](https://github.com/facebookresearch/sam3), [SAM3-I](https://github.com/debby-0527/SAM3-I), [Qwen3.5 and Qwen3-VL](https://huggingface.co/Qwen), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [DINOv2](https://github.com/facebookresearch/dinov2) and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- **Methods and code**: [SegAgent](https://github.com/aim-uofa/SegAgent), [SimpleClick](https://github.com/uncbiag/SimpleClick), [ms-swift](https://github.com/modelscope/ms-swift), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), [UAD](https://github.com/TangYihe/unsup-affordance) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
- **Datasets**: RAGNet, InstructPart, HANDAL, EgoObjects, Open X-Embodiment, GraspNet-1Billion, 3DOI and Objects365, listed with links in [A2A-Bench](./A2A-Bench#data-sources-and-licensing).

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
