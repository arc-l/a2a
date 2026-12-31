<h1 align="center">Affordance2Action (A2A)</h1>
<p align="center"><b>Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation</b></p>

<p align="center">
  <a href="https://arc-l.github.io/a2a/"><img src="https://img.shields.io/badge/Project-Page-1e3a8a"></a>
  <img src="https://img.shields.io/badge/Code-Partial%20Release-f97316">
  <a href="https://ieeexplore.ieee.org/document/11849530"><img src="https://img.shields.io/badge/Paper-IEEE%20RA--L-16a34a"></a>
  <a href="https://arxiv.org/abs/2606.04172"><img src="https://img.shields.io/badge/arXiv-2606.04172-b31b1b"></a>
</p>

<p align="center">🎉 Accepted to <a href="https://doi.org/10.1109/LRA.2026.3764850"><b>IEEE Robotics and Automation Letters (RA-L)</b></a>! Will be presented at <b>ICRA 2027</b>.</p>

---

> ## 🚀 Code Release (in progress)
>
> **A2A-AffordGen** — our agent-assisted annotation pipeline — is now available in
> [`A2A-AffordGen/`](./A2A-AffordGen). **Training data and model weights are on Hugging Face**:
> the grounding training pool and AffordGen training records
> ([dataset](https://huggingface.co/datasets/LitaoLiu/a2a)), and **A2A-GroundingModel** ([model](https://huggingface.co/LitaoLiu/a2a)).
> The A2A-Bench evaluation sets (SAG, MAG and TRPS, 200 queries each) are in the same dataset
> repository. A2A-Policy is released as training and evaluation code only. See the component
> cards below for the exact scope of this release.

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

## Components

| Component | Description | Link |
|---|---|---|
| **A2A-AffordGen** | Agent-assisted annotation pipeline | [Code](./A2A-AffordGen) |
| **A2A-Bench** | Scene-level, task-conditioned, one-to-many affordance benchmark | [Training data](./A2A-Bench#download) · [Evaluation sets](./A2A-Bench#evaluation-sets) |
| **A2A-GroundingModel** | Task-conditioned part grounding with adapters and text-conditioned visual prompts in frozen SAM3 | [Code and weights](./A2A-GroundingModel) |
| **A2A-Policy** | Manipulation policy guided by affordance priors | [Code](./A2A-Policy) |

## Downloads

Training data, evaluation sets and weights are hosted on Hugging Face (about 37.5 GB in total):

- [Training data and evaluation sets — `LitaoLiu/a2a` (dataset)](https://huggingface.co/datasets/LitaoLiu/a2a): all 16 training ZIPs, the evaluation ZIP, `SHA256SUMS` and extraction instructions.
- [Model weights — `LitaoLiu/a2a` (model)](https://huggingface.co/LitaoLiu/a2a): A2A-GroundingModel weights and configuration, the A2A-AffordGen LoRA adapter, and `SHA256SUMS`.

```bash
pip install -U huggingface_hub
hf download LitaoLiu/a2a --repo-type dataset --local-dir A2A-Bench   # training data and evaluation sets
hf download LitaoLiu/a2a --local-dir checkpoints                     # A2A-GroundingModel and A2A-AffordGen LoRA
cd A2A-Bench/train && sha256sum -c SHA256SUMS
```

| Artifact | Contents |
|---|---|
| `train/A2A-Training-assets-001-of-015.zip` through `015-of-015.zip`, plus `train/A2A-Training-metadata.zip` (dataset repo) | 43,179 grounding training records and 149,134 AffordGen training records; 174,497 shared image/mask assets |
| `eval/A2A-Bench-eval.zip` (dataset repo) | Evaluation sets SAG, MAG and TRPS: 200 queries each |
| `A2A-GroundingModel.pt` (model repo) | Fine-tuned grounding weights, with optimizer state removed |
| `A2A-AffordGen-LoRA/` (model repo) | LoRA adapter of the A2A-AffordGen click policy (base model Qwen3.5-9B) |
| `train/README.txt`, `SHA256SUMS` in each repo | Extraction instructions and file checksums |

The training data and A2A-GroundingModel weights are mirrored on [Rutgers Box](https://rutgers.box.com/s/inc77v41aehwfdyp6utwmxpmhrwo1j2p).

Extract all 16 training ZIPs into the same directory; follow the
[training-data instructions](./A2A-Bench#download) to resolve the shared asset paths.
No policy weights are released; train A2A-Policy with the code in
[`A2A-Policy/`](./A2A-Policy).
Source dataset splits and third-party terms are retained; this release does not certify
image-level train/validation disjointness or assign a new license to upstream assets.

## Citation

```bibtex
@article{liu2026a2a,
  title   = {Affordance2Action: Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation},
  author  = {Liu, Litao and Han, Yifan and Yi, Pengfei and Yu, Wenbo and Wang, Hanqing and
             Du, Haoran and Yuan, Enze and Yuan, Zilin and Feng, Ruiding and Liu, Michael and
             Zhang, Qi and Yu, Jingjin},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3764850}
}
```
