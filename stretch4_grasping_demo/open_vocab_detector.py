"""
Finds the object described by text with an open-vocabulary object detector. Used in
place of Molmo 2 when running the demo locally on the robot (--local), because an 8B
parameter VLM is too large and slow for the robot's integrated GPU.

The default detector is OWLv2 (google/owlv2-base-patch16-ensemble, Apache 2.0). Models
from the OWL-ViT and OWLv2 families on Hugging Face are supported.
"""
import numpy as np
import torch

DEFAULT_DETECTOR_MODEL_ID = 'google/owlv2-base-patch16-ensemble'


class OpenVocabDetector:
    """
    Detects instances of a text-described object and picks the one the Molmo 2 prompt
    asks for: the closest instance (using the depth image), and among instances at about
    the same distance, the most centered one.
    """
    name = 'OWLv2'

    def __init__(self, model_id=DEFAULT_DETECTOR_MODEL_ID, device='cpu', dtype=torch.float32,
                 score_threshold=0.15, relative_score_threshold=0.5, close_depth_tolerance_m=0.05,
                 nms_iou_threshold=0.5):
        """
        score_threshold: minimum detection score to consider an instance at all.
        relative_score_threshold: instances must also score at least this fraction of
            the best score, so a weak lookalike close to the camera does not win over
            a confident detection.
        close_depth_tolerance_m: instances within this distance of the closest one count
            as equally close, and the most centered of them is chosen.
        nms_iou_threshold: overlapping boxes above this IoU are treated as one instance.
        """
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        print(f"Loading open-vocabulary detector ({model_id}) on {device} ({dtype})...")
        self.processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, dtype=dtype).to(device).eval()
        model_type = self.model.config.model_type
        if model_type not in ('owlv2', 'owlvit'):
            raise ValueError(f"Unsupported detector model type '{model_type}' for {model_id}. Use an OWL-ViT or OWLv2 model.")
        # OWLv2 pads images to a square before detection, so its boxes are relative to that square.
        self.pads_to_square = model_type == 'owlv2'
        self.name = 'OWLv2' if model_type == 'owlv2' else 'OWL-ViT'
        self.device = device
        self.dtype = dtype
        self.score_threshold = score_threshold
        self.relative_score_threshold = relative_score_threshold
        self.close_depth_tolerance_m = close_depth_tolerance_m
        self.nms_iou_threshold = nms_iou_threshold

    def detect_all(self, rgb_image, object_description):
        """Returns boxes (N x 4, x_min y_min x_max y_max in pixels) and scores (N) for every instance found."""
        H, W = rgb_image.shape[:2]
        inputs = self.processor(text=[[f"a photo of a {object_description}"]], images=rgb_image, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.no_grad():
            outputs = self.model(**inputs)
        target_size = (max(H, W), max(H, W)) if self.pads_to_square else (H, W)
        result = self.processor.post_process_grounded_object_detection(
            outputs, threshold=self.score_threshold, target_sizes=[target_size])[0]
        boxes = result['boxes'].float().cpu()
        scores = result['scores'].float().cpu()
        if len(boxes) > 1:
            import torchvision
            keep = torchvision.ops.nms(boxes, scores, self.nms_iou_threshold)
            boxes, scores = boxes[keep], scores[keep]
        boxes = boxes.numpy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H - 1)
        return boxes, scores.numpy()

    @staticmethod
    def _box_depth_m(box, depth_image):
        """Median valid depth over the central half of the box, which is more likely to be on the object than the box edges."""
        x0, y0, x1, y1 = box
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
        region = depth_image[int(cy - hh):int(np.ceil(cy + hh)) + 1, int(cx - hw):int(np.ceil(cx + hw)) + 1]
        valid = region[region > 0]
        return np.median(valid) / 1000.0 if valid.size > 0 else None

    def detect(self, rgb_image, object_description, depth_image=None):
        """
        Returns (point, box, text): the chosen instance's box center (x, y) and box
        (x_min, y_min, x_max, y_max) in pixels, or None for both if nothing was found,
        and a one-line description of the result for display.
        """
        H, W = rgb_image.shape[:2]
        boxes, scores = self.detect_all(rgb_image, object_description)
        if len(boxes) == 0:
            return None, None, "Object not found."

        candidates = np.flatnonzero(scores >= self.relative_score_threshold * scores.max())
        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
        off_center = np.linalg.norm(centers - np.array([W / 2, H / 2]), axis=1)

        depths = {}
        if depth_image is not None and depth_image.shape[:2] == (H, W):
            for i in candidates:
                d = self._box_depth_m(boxes[i], depth_image)
                if d is not None:
                    depths[i] = d
        if depths:
            closest = min(depths.values())
            candidates = [i for i in depths if depths[i] <= closest + self.close_depth_tolerance_m]
        chosen = min(candidates, key=lambda i: off_center[i])

        box = tuple(int(round(v)) for v in boxes[chosen])
        point = (int(round(centers[chosen][0])), int(round(centers[chosen][1])))
        depth_str = f", {depths[chosen]:.2f} m away" if chosen in depths else ""
        text = f"Found at {point} (score {scores[chosen]:.2f}{depth_str}); {len(boxes)} detection(s)."
        return point, box, text
