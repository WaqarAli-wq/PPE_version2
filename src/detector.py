import os
import cv2
import numpy as np
from PIL import Image
import pillow_heif
from typing import List, Dict, Any, Union, Optional
from ultralytics import YOLO

pillow_heif.register_heif_opener()

# Raw model class name -> our category. "no-*" classes are negative evidence (item missing).
CATEGORY_MAP = {
    "hardhat": "helmet",
    "helmet": "helmet",
    "no-hardhat": "no_helmet",
    "safety vest": "vest",
    "vest": "vest",
    "no-safety vest": "no_vest",
    "gloves": "gloves",
    "person": "person",
}


def load_image_bgr(path: str) -> np.ndarray:
    """Load an image (HEIC, JPG, PNG) as an OpenCV BGR array."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    pil_img = Image.open(path).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def pick_device() -> str:
    """Use the first CUDA GPU if PyTorch can see one, else the CPU."""
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


class PPEDetector:
    """YOLOv8 PPE detector, limited to the classes the audit uses."""

    def __init__(self, ppe_weights: str = "models/ppe_construction_yolov8.pt",
                 conf: float = 0.25, device: Optional[str] = None):
        self.conf = conf
        self.device = device or pick_device()
        self.ppe_model = YOLO(ppe_weights)
        # Only ask the model for classes we use: less NMS work, no unused boxes
        self.class_ids = [i for i, n in self.ppe_model.names.items() if n.lower() in CATEGORY_MAP]

    def detect(self, img_input: Union[str, np.ndarray], conf: Optional[float] = None,
               imgsz: int = 1280) -> List[Dict[str, Any]]:
        """Run inference on an image (path or BGR array) and return structured detections."""
        bgr_img = load_image_bgr(img_input) if isinstance(img_input, str) else img_input
        res = self.ppe_model.predict(
            bgr_img, conf=self.conf if conf is None else conf, imgsz=imgsz,
            classes=self.class_ids, device=self.device, verbose=False,
        )[0]

        names = self.ppe_model.names
        boxes = res.boxes
        return [
            {"label": names[c], "category": CATEGORY_MAP[names[c].lower()], "conf": float(s),
             "bbox": [int(v) for v in b]}
            for b, c, s in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int),
                               boxes.conf.cpu().numpy())
        ]
