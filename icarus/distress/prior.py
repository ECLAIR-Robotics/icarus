"""A frozen open-vocabulary prior for "person lying on the floor", from a grayscale or RGB image.

OWL-ViT predicts one box per image patch and scores every patch against text prompts, so a
single forward pass gives both:

- boxes for the detection pipeline (distress_node: box -> depth -> goal for rl_nav), and
- the policy's prior vector: `angular_bins` paints the angular span of every detection that
  passes `posture_ok` (mjwarp/distress_env.py simulates exactly that vector).

Per-patch distress score: raw = sigmoid(best positive logit) * sigmoid(NEGATIVE_SHARPNESS *
(best positive logit - best negative logit)), then mapped linearly from `score_range` to 0-1.

Prompt choice, from probing owlvit-base-patch32 (see the PR notes): "a person lying on the floor"
scores 0.25-0.36 on people lying down and 0.05-0.08 on a standing person, so it carries posture
by itself. Posture negatives ("a person standing", "walking") fire as strongly on lying people as
on standing ones, so contrasting against them hurts; the negatives are the objects a low robot
confuses with a body on the floor. Grayscale input scores within ~0.03 of RGB.

On the robot (distress_tests/, 2026-12-07) the score alone does not separate lying from
kneeling, crawling or sitting seen from 26 cm: they reach 0.53 against 0.49-0.94 for lying. Box
shape does: lying boxes were 1.8-3.3x wider than tall, every other pose 0.7-1.3x. Hence
`posture_ok`, which also accepts a narrow box whose top depth puts low above the floor (a person
lying end-on to the camera).

The text embeddings are computed once; each frame runs only the image tower and heads. Pure
numpy in and out, no ROS: use it offline on logged images too.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

DEFAULT_MODEL = "google/owlvit-base-patch32"
DEFAULT_POSITIVE = (
    "a person lying on the floor",
    "a person collapsed on the ground",
)
DEFAULT_NEGATIVE = (
    "a pile of clothes on the floor",
    "a bag on the floor",
    "a blanket on the floor",
)
# Raw scores this low are background, this high are a clear detection. Calibrated on a handful of
# web images only: re-fit on the robot's own camera (low viewpoint) before relying on it.
DEFAULT_SCORE_RANGE = (0.1, 0.35)
NEGATIVE_SHARPNESS = 4.0
MIN_ASPECT = 1.5  # box width / height
MAX_TOP_HEIGHT = 0.6  # m above the floor, for boxes too narrow to pass on shape


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in input-image pixels
    score: float  # calibrated distress score of its patch, 0-1
    raw: float  # sigmoid of the best positive-prompt logit
    contrast: float  # sigmoid(sharpness * (best positive - best negative logit)): 1 = not a confuser
    patch: tuple[int, int]  # row, column in the patch grid

    @property
    def aspect(self) -> float:
        return (self.box[2] - self.box[0]) / max(self.box[3] - self.box[1], 1e-6)


@dataclass
class PriorResult:
    detections: list[Detection]  # above the score threshold, after NMS, best first
    patch_score: np.ndarray  # (rows, cols) distress score per patch
    patch_centre_u: np.ndarray  # (cols,) input-image x of each patch column's centre
    patch_valid: np.ndarray  # (cols,) False where the column is padding beyond the image
    embeddings: np.ndarray | None = field(default=None, repr=False)  # (rows, cols, D) unit vectors


class DistressPrior:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        positive: tuple[str, ...] = DEFAULT_POSITIVE,
        negative: tuple[str, ...] = DEFAULT_NEGATIVE,
        device: str | None = None,
        half: bool = True,
        score_range: tuple[float, float] = DEFAULT_SCORE_RANGE,
        score_threshold: float = 0.4,
        nms_iou: float = 0.3,
        keep_embeddings: bool = False,
    ) -> None:
        from transformers import AutoProcessor, Owlv2ForObjectDetection, OwlViTForObjectDetection

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if half and self.device.startswith("cuda") else torch.float32
        self._v2 = "owlv2" in model_id.lower()
        cls = Owlv2ForObjectDetection if self._v2 else OwlViTForObjectDetection
        self.model = cls.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.positive, self.negative = tuple(positive), tuple(negative)
        self.score_range = score_range
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        self.keep_embeddings = keep_embeddings
        self._n_pos = len(self.positive)
        with torch.inference_mode():
            text = self.processor(text=[*self.positive, *self.negative], return_tensors="pt").to(self.device)
            tower = self.model.owlv2 if self._v2 else self.model.owlvit
            self._queries = tower.get_text_features(input_ids=text["input_ids"], attention_mask=text["attention_mask"])[None]

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> PriorResult:
        """`image`: (H, W) uint8 grayscale, or (H, W, 3) uint8 RGB."""
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        height, width = image.shape[:2]
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        feature_map = self.model.image_embedder(pixel_values=pixels)[0]
        _, rows, cols, dim = feature_map.shape
        feats = feature_map.reshape(1, rows * cols, dim)
        logits, class_embeds = self.model.class_predictor(feats, self._queries.to(self.dtype), None)
        boxes = self.model.box_predictor(feats, feature_map)[0].float()  # cxcywh, 0-1
        logits = logits[0].float()  # patches, queries

        best_pos = logits[:, : self._n_pos].max(dim=1).values
        raw = torch.sigmoid(best_pos)
        contrast = torch.ones_like(raw)
        if logits.shape[1] > self._n_pos:
            contrast = torch.sigmoid(NEGATIVE_SHARPNESS * (best_pos - logits[:, self._n_pos :].max(dim=1).values))
        lo, hi = self.score_range
        score = ((raw * contrast - lo) / (hi - lo)).clamp(0.0, 1.0)

        # OWL-ViT squashes the image to a square; OWLv2 pads it to one (bottom/right) first.
        sx, sy = (max(width, height),) * 2 if self._v2 else (width, height)
        xyxy = torch.stack(
            (
                (boxes[:, 0] - boxes[:, 2] / 2) * sx,
                (boxes[:, 1] - boxes[:, 3] / 2) * sy,
                (boxes[:, 0] + boxes[:, 2] / 2) * sx,
                (boxes[:, 1] + boxes[:, 3] / 2) * sy,
            ),
            dim=1,
        )
        xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, width)
        xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, height)

        keep = _nms(xyxy.cpu().numpy(), score.cpu().numpy(), self.score_threshold, self.nms_iou)
        score_np, raw_np, contrast_np, xyxy_np = (t.cpu().numpy() for t in (score, raw, contrast, xyxy))
        detections = [
            Detection(
                box=tuple(float(v) for v in xyxy_np[i]),
                score=float(score_np[i]),
                raw=float(raw_np[i]),
                contrast=float(contrast_np[i]),
                patch=(int(i // cols), int(i % cols)),
            )
            for i in keep
        ]
        centre_u = (np.arange(cols) + 0.5) / cols * sx
        embeddings = None
        if self.keep_embeddings:
            embeddings = class_embeds[0].float().reshape(rows, cols, -1).cpu().numpy()
        return PriorResult(
            detections=detections,
            patch_score=score_np.reshape(rows, cols),
            patch_centre_u=centre_u,
            patch_valid=centre_u < width,
            embeddings=embeddings,
        )


def angular_bins(detections: list[Detection], fx: float, cx: float, bins: int, fov_half: float) -> np.ndarray:
    """The policy's prior vector: each bin whose centre lies in an accepted detection's angular span
    takes the highest such score; every other bin is 0. CCW positive like base_link, so bin 0 is
    the rightmost sector. Must match distress_env.deploy_spec()["prior"]["binning"].

    Pass only detections that passed the posture check (`posture_ok`). The raw patch map is not
    used: on the robot it lights up for seated and kneeling people in 65% of frames.
    """
    out = np.zeros(bins, dtype=np.float32)
    centres = -fov_half + (np.arange(bins) + 0.5) * (2 * fov_half / bins)
    for det in detections:
        left, right = np.arctan2(cx - det.box[0], fx), np.arctan2(cx - det.box[2], fx)
        covered = (centres >= right) & (centres <= left)
        if not covered.any():  # narrower than a bin: the bin holding its centre
            centre = np.arctan2(cx - (det.box[0] + det.box[2]) / 2, fx)
            covered = np.abs(centres - centre) <= fov_half / bins
        out[covered] = np.maximum(out[covered], det.score)
    return out


def posture_ok(det: Detection, min_aspect: float = MIN_ASPECT, top_height: float | None = None, max_height: float = MAX_TOP_HEIGHT) -> bool:
    """A box counts as someone lying down if it is wide (side-on), or, when depth could measure it,
    if its top is low above the floor (catches a person lying end-on to the camera)."""
    if det.aspect >= min_aspect:
        return True
    return top_height is not None and top_height <= max_height


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float, iou: float) -> list[int]:
    """Greedy NMS in numpy: torchvision is awkward to install on a Jetson."""
    order = [int(i) for i in np.argsort(-scores) if scores[i] >= threshold]
    area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        if not order:
            break
        rest = np.array(order)
        w = (np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])).clip(0)
        h = (np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])).clip(0)
        overlap = w * h / (area[i] + area[rest] - w * h + 1e-9)
        order = [j for j, o in zip(order, overlap) if o <= iou]
    return keep
