"""Image + instruction -> part masks with A2A-GroundingModel (SAM3 preprocessing and post-processing)."""

from typing import Dict, List, Sequence

import numpy as np
import torch
from PIL import Image

from sam3.eval.postprocessors import PostProcessImage
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import Datapoint, FindQueryLoaded, Image as DataImage, InferenceMetadata
from sam3.train.transforms.basic_for_api import ComposeAPI, NormalizeAPI, RandomResizeAPI, ToTensorAPI

from .model import ORACLE_TEXT_TYPE, TASK_TEXT_TYPE

RESOLUTION = 1008
NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]


def build_transform(resolution: int = RESOLUTION):
    return ComposeAPI(transforms=[
        RandomResizeAPI(sizes=resolution, max_size=resolution, square=True, consistent_transform=False),
        ToTensorAPI(),
        NormalizeAPI(mean=NORM_MEAN, std=NORM_STD),
    ])


def make_datapoint(image: Image.Image, instruction: str, index: int, transform) -> Datapoint:
    w, h = image.size
    text = {"concept": [instruction], "simple_query": [instruction], "complex_query": [instruction]}
    dp = Datapoint(find_queries=[], images=[DataImage(data=image, objects=[], size=[h, w])])
    dp.find_queries.append(FindQueryLoaded(
        query_text=text, image_id=0, object_ids_output=[], is_exhaustive=True, query_processing_order=0,
        inference_metadata=InferenceMetadata(
            coco_image_id=index, original_image_id=index, original_category_id=1,
            original_size=[h, w], object_id=0, frame_index=0,
        ),
    ))
    return transform(dp)


def collate(datapoints: Sequence[Datapoint]):
    return collate_fn_api(list(datapoints), dict_key="batch")["batch"]


class GroundingPredictor:
    """Wraps an ``A2AGroundingModel`` for inference.

    ``predict`` returns, per (image, instruction) pair, every detection whose
    score passes ``threshold`` (``masks``: K x H x W bool at the original image
    size, ``scores``: K) and their union (``mask``), which is the single
    task-conditioned part mask used for evaluation.
    """

    def __init__(self, model, threshold: float = 0.5, device: str = "cuda", amp: bool = True,
                 resolution: int = RESOLUTION):
        """``resolution`` must match the ``resolution`` the model was built with."""
        self.model = model.eval()
        self.device = torch.device(device)
        self.amp = amp and self.device.type == "cuda"
        self.transform = build_transform(resolution)
        self.postprocessor = PostProcessImage(
            max_dets_per_img=-1, iou_type="segm", use_original_sizes_box=True,
            use_original_sizes_mask=True, convert_mask_to_rle=False,
            detection_threshold=threshold, to_cpu=True,
        )

    @torch.inference_mode()
    def predict(self, images: Sequence[Image.Image], instructions: Sequence[str], route: str = "task") -> List[Dict]:
        assert len(images) == len(instructions)
        text_type = {"task": TASK_TEXT_TYPE, "oracle": ORACLE_TEXT_TYPE}[route]
        dps = [make_datapoint(im.convert("RGB"), ins, i, self.transform)
               for i, (im, ins) in enumerate(zip(images, instructions))]
        batch = copy_data_to_device(collate(dps), self.device, non_blocking=True)
        captions = [t["complex_query"][0] for t in batch.find_text_batch]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            out = self.model.forward_routes(batch, [(captions, text_type, route)])
        processed = self.postprocessor.process_results(out, batch.find_metadatas)

        results = []
        for i, im in enumerate(images):
            w, h = im.size
            det = processed.get(i)
            if det is None or len(det["masks"]) == 0:
                masks = np.zeros((0, h, w), dtype=bool)
                scores = np.zeros((0,), dtype=np.float32)
            else:
                masks = det["masks"]
                masks = masks.cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
                if masks.ndim == 4:
                    masks = masks[:, 0]
                masks = masks > 0.5 if masks.dtype != np.bool_ else masks
                scores = det["scores"]
                scores = scores.float().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores, np.float32)
            union = masks.any(0) if len(masks) else np.zeros((h, w), dtype=bool)
            results.append({"masks": masks, "scores": scores, "mask": union})
        return results
