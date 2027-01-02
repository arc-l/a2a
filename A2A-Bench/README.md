<div align="center">

# A2A-Bench

**A scene-level, task-conditioned, one-to-many part-affordance grounding benchmark**

Part of [**Affordance2Action (A2A)**](https://arc-l.github.io/a2a/) ·
[Project Page](https://arc-l.github.io/a2a/) ·
built with [A2A-AffordGen](../A2A-AffordGen)

</div>

---

> **Status: training data and evaluation sets available.** Download the grounding
> training pool, AffordGen training records and evaluation sets from
> [Hugging Face](https://huggingface.co/datasets/LitaoLiu/a2a).
> The archive layout and JSONL schema are documented under [Download](#download) and
> [Evaluation sets](#evaluation-sets); the historical annotation format below is not
> the layout of this release.

A2A-Bench targets **task-conditioned part affordance grounding** in everyday,
multi-object scenes. Unlike grasp-only or object-level affordance datasets, it
grounds natural-language instructions to **functional parts**, and explicitly
covers the **one-to-many** setting: the same object can afford different
interactions across tasks, and a single task can map to *multiple* valid
functional regions in a cluttered scene.

The historical annotation format links an **object → part → affordance → action**
and provides **six instruction phrasings** that span the spectrum from *task reasoning*
(TRPS-style, "if I want to open the cabinet, which part …") to *oracle referring*
(ORPS-style, "the handle of the cabinet"). The released training pool combines
multiple source datasets, and its number of task phrasings varies by record.

## Highlights

- **Real images**, natural multi-object scenes (not synthetic).
- **Part-level masks** paired with every annotation.
- **Paired ORPS and TRPS queries** — ORPS queries name the part; TRPS queries state only the task.
- **Single- and multi-region** (one-to-many) instruction correspondences.
- A broad affordance vocabulary (*hold, support, cut, contain, grasp, grip,
  pull, lift, twist, press, pour, drag, pierce, display, cover, …*).

| Split | Content | Size |
|---|---|---|
| **Grounding training pool** | 43,041 records; 96,961 referenced images/masks, including available scene-instance masks | Released |
| **AffordGen training records** | 148,294 records; 107,627 referenced RGB/overlay images | Released |
| **Evaluation sets** | SAG, MAG and TRPS: 200 queries each | Released |

> The two training datasets share 31,264 assets and use 173,324
> unique resources in total. These counts describe the released training manifests, not
> a finalized evaluation benchmark. Existing source splits are retained; source
> train/validation image overlap has not been redefined, and image-level
> disjointness is not certified.

---

## Historical annotation format

The following layout describes the earlier annotation tooling. For
the released training ZIPs, use the [download layout](#download) and the
`training-pool` loader option below.

```
A2A-Bench/
├── InstructPart/
│   ├── data_all.json          # list of records (schema below)
│   ├── images/                # <image_path> RGB images
│   └── masks/                 # per-part binary masks
└── train/
    └── annotations.json       # agent-annotated training records (same schema as data_all.json)
```

The legacy `instructpart` and `train` loader options use this layout.

### Annotation schema (`data_all.json`, `train/annotations.json`)

A JSON list; each record is one image with a `part_list` of one or more parts:

```json
{
  "image_path": "45514228_f89388bda9_o.jpg",
  "part_list": [
    {
      "object": "cabinet",
      "part": "handle",
      "affordance": "drag",
      "action": "open",
      "instruction": [
        "If I want to open the cabinet, which part in the picture should be used?",
        "Which part of the cabinet should I use to open it?",
        "Where is the handle of the cabinet in this image?",
        "Where is the handle of the cabinet that can be dragged in this image?",
        "handle of the cabinet",
        "handle of the cabinet that can be dragged"
      ]
    }
  ]
}
```

- `instruction[0:2]` — **task reasoning** (TRPS-style; the part is not named).
- `instruction[2:4]` — **oracle referring** (ORPS-style) with location/affordance cues.
- `instruction[4:6]` — **short ORPS-style** phrases.
- Multiple entries in `part_list` (or multiple records sharing an image) express
  the **one-to-many** / multi-region cases.
- The matching mask lives in `masks/` (see the per-record/per-part naming used
  by the reference loader).

---

## Download

[Download training data from Hugging Face (`LitaoLiu/a2a`, dataset)](https://huggingface.co/datasets/LitaoLiu/a2a).

Download `A2A-Training-metadata.zip` and **all 8** files named
`A2A-Training-assets-001-of-008.zip` through `A2A-Training-assets-008-of-008.zip`
(about 15 GB). Each ZIP is independently extractable; extract every ZIP into the
same directory. The `train/` folder also contains `README.txt` and `SHA256SUMS`.
Model weights are in the [model repository](https://huggingface.co/LitaoLiu/a2a). Allow about 50 GB for the
training data, including the files added in the [next step](#add-the-objects365-and-egoobjects-images).

```bash
hf download LitaoLiu/a2a --repo-type dataset --local-dir A2A-Bench
cd A2A-Bench/train
sha256sum -c SHA256SUMS
mkdir -p extracted
for archive in A2A-Training-*.zip; do unzip -oq "$archive" -d extracted; done
```

On Windows, compare `Get-FileHash -Algorithm SHA256` output with `SHA256SUMS`.
SHA256 hashes of the archived files are included in the metadata ZIP.

```text
extracted/A2A-Training/
├── A2A-Bench-training-pool/
│   ├── train.jsonl
│   ├── files.jsonl
│   ├── dataset_info.json
│   └── README.txt
├── A2A-AffordGen-train/
│   ├── train.jsonl
│   ├── files.jsonl
│   ├── dataset_info.json
│   └── README.txt
├── assets/                       # resources shared by both training datasets
├── rebuild/                      # annotations read by fetch_images.py
└── asset-integrity.jsonl          # paths relative to A2A-Training/
```

Paths in each dataset's `train.jsonl` and `files.jsonl` are **relative to that
manifest's directory**, so `../assets/` resolves to the shared resource tree.
Resolve them before passing records to tools that require absolute paths:

```python
image_path = (manifest_path.parent / row["image_path"]).resolve()
```

Grounding records contain `image_path`, `mask_path`, `object_name`, `part_name`,
`part_phrase`, `affordance`, `tasks`, `source`, and `split`; some records also
contain `instance_mask_paths` and `scene_instructions`. `mask_path` is the target
union mask, and available per-instance masks are listed separately.
AffordGen records contain `messages` and `images`, with the same relative-path
convention. IoU values in AffordGen training messages are annotation-derived
supervision, not an online ground-truth measurement interface.

The training archives contain only the training manifests and their referenced assets.

### Add the Objects365 and EgoObjects images

The terms of Objects365 and EgoObjects do not allow us to redistribute their images, so for
these two datasets the archives contain our annotations only. [`fetch_images.py`](./fetch_images.py) downloads the images from
their original sources, checks them, and rebuilds the files we made from them (object crops and
click overlays). From the repository root:

```bash
pip install numpy pillow pycocotools
# evaluation sets
python A2A-Bench/fetch_images.py --root A2A-Bench/eval --accept-terms --egoobjects EgoObjectsV1_images.zip
# training data
python A2A-Bench/fetch_images.py --root A2A-Bench/train/extracted/A2A-Training --accept-terms --egoobjects EgoObjectsV1_images.zip
```

- **Objects365:** fully automatic. Only the images we use are read from the original archives:
  about 3 GB of traffic for the training data, less than 0.5 GB for the evaluation sets.
- **EgoObjects:** first accept the license on
  [Meta's download page](https://ai.meta.com/datasets/egoobjects-downloads/) and get
  `EgoObjectsV1_images.zip` (about 40 GB). The matching part masks are read from the public RAGNet
  release. Without `--egoobjects`, the script adds Objects365 only, which is all MAG and TRPS need.
- Run it again to continue after an interruption; `--check` lists what is still missing.
- Images, masks and EgoObjects overlays are restored exactly. About 1,000 Objects365 crops and the
  5,500 overlays drawn on them differ from ours by small JPEG differences (about 1 gray level of 255).

| | In our archives | Added by the script |
|---|---|---|
| Training assets | 89,004 | 84,320 |
| Evaluation images | 101 | 499 |

## Evaluation sets

Our test sets: SAG, MAG and TRPS, with 200 queries each. From the repository root:

```bash
hf download LitaoLiu/a2a --repo-type dataset --include "eval/*" --local-dir A2A-Bench
cd A2A-Bench/eval && sha256sum -c SHA256SUMS && cd ..
unzip -oq eval/A2A-Bench-eval.zip          # creates eval/SAG, eval/MAG, eval/TRPS
```

Then [add the Objects365 and EgoObjects images](#add-the-objects365-and-egoobjects-images).
The file format and evaluation commands are in `eval/README.md` inside the ZIP.

## Loading

A dependency-light reference loader is provided:

```bash
python load_a2a_bench.py --root ./extracted/A2A-Training --split training-pool --stats
python load_a2a_bench.py --root . --split eval --stats          # SAG, MAG and TRPS
```

See [`load_a2a_bench.py`](./load_a2a_bench.py) for iterating the released grounding
records and resolving image/mask paths. Its other options support the historical
formats documented above.

---

## Data sources and licensing

The grounding training pool builds on six public datasets and on our own annotation
of Objects365 scenes. For the records from public datasets, the **images and masks come
from those datasets**; we filtered them, unified the mask format, and added part phrases
and task instructions with the help of Qwen3-VL-32B-Instruct.

| Source | Records | Images and masks | Terms |
|---|---|---|---|
| [EgoObjects](https://github.com/facebookresearch/EgoObjects) | 12,459 | not included; added by `fetch_images.py` | [EgoObjects Dataset License Agreement](https://ai.meta.com/datasets/egoobjects-dataset/) |
| [Open X-Embodiment](https://github.com/google-deepmind/open_x_embodiment) (Bridge, RT-1) | 11,182 | via RAGNet | CC BY 4.0; see each sub-dataset |
| [HANDAL](https://github.com/NVlabs/HANDAL) | 8,367 | via RAGNet | CC BY-NC-SA 4.0 |
| [InstructPart](https://github.com/zifuwan/InstructPart) | 2,340 | InstructPart | see its repository; Flickr and AGD20K images keep their licenses |
| [GraspNet-1Billion](https://graspnet.net/) | 1,827 | via RAGNet | CC BY-NC-SA 4.0 |
| [3DOI](https://jasonqsy.github.io/3DOI/) | 1,005 | via RAGNet | see its project page; EPIC-KITCHENS and Omnidata images keep their licenses |
| [Objects365](https://www.objects365.org/) | 5,861 | masks annotated by us; images added by `fetch_images.py` | [Objects365 terms](https://www.objects365.org/download.html) (academic use) |

"via RAGNet" means the copy distributed with [RAGNet](https://github.com/wudongming97/AffordanceNet).
Images and masks from these datasets, and material derived from them, keep the original
terms wherever they appear in this release. Several of them allow non-commercial use only.
Our own contributions (part phrases, task instructions and the masks we annotated) are
released under **CC BY 4.0**.

If you use this data, please also cite the datasets it builds on:
[RAGNet](https://arxiv.org/abs/2507.23734), [InstructPart](https://arxiv.org/abs/2505.18291),
[HANDAL](https://arxiv.org/abs/2308.01477), [EgoObjects](https://arxiv.org/abs/2309.08816),
[Open X-Embodiment](https://arxiv.org/abs/2310.08864), [3DOI](https://arxiv.org/abs/2305.09664),
[GraspNet-1Billion](https://graspnet.net/) and [Objects365](https://www.objects365.org/).

---

## Remaining release work

- [x] Package the existing training manifests, with recorded counts and shared assets.
- [x] Replace internal asset paths with portable relative paths and verify all references.
- [x] Publish training resources and checksum manifests on Hugging Face.
- [x] Publish the evaluation sets.
- [ ] Document final split boundaries.
- [ ] Complete source-by-source attribution and licensing documentation.
- [x] License of our own annotations: CC BY 4.0; upstream images and masks are not relicensed.

---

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
