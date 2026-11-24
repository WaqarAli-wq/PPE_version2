import cv2
import numpy as np
from typing import Dict, List, Optional
from ultralytics import YOLO

# COCO keypoint indices
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10
KPT_CONF = 0.4


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels in common human skin-tone HSV ranges."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, 35, 50), (25, 200, 255))
    high = cv2.inRange(hsv, (165, 35, 50), (180, 200, 255))
    return (low | high) > 0


class PoseSafetyAnalyzer:
    """
    Pose-guided PPE checks on person crops:
    - Full sleeves: little skin visible along the forearm (elbow -> wrist)
    - Gloves: little skin visible in a patch around each wrist
    Each check returns True/False, or None (unknown) when the arm/wrist is not visible.
    """

    def __init__(self, pose_weights: str = "models/yolov8n-pose.pt", device: Optional[str] = None,
                 imgsz: int = 256):
        self.pose_model = YOLO(pose_weights)
        self.device = device
        # Person crops are small (median ~135 px tall in our site videos). 256 px input was
        # 3.7x faster than the 640 default AND found wrists more often (less upscaling blur).
        self.imgsz = imgsz

    def analyze_people(self, crops: List[np.ndarray]) -> List[Dict[str, Optional[bool]]]:
        """Analyze several person crops with ONE batched pose inference."""
        if not crops:
            return []
        results = self.pose_model.predict(crops, imgsz=self.imgsz, device=self.device, verbose=False)
        return [self._analyze(crop, res) for crop, res in zip(crops, results)]

    @staticmethod
    def _analyze(crop: np.ndarray, res) -> Dict[str, Optional[bool]]:
        out = {"full_sleeves": None, "gloves": None}
        if res.keypoints is None or len(res.keypoints) == 0 or res.keypoints.conf is None:
            return out

        h, w = crop.shape[:2]
        kpts = res.keypoints.xy.cpu().numpy()[0]
        confs = res.keypoints.conf.cpu().numpy()[0]
        skin = skin_mask(crop)

        # 1. Full sleeves: sample a 3x3 neighbourhood at 12 points along each forearm
        alphas = np.linspace(0.15, 0.85, 12)[:, None]
        offsets = np.array([(dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2)])
        arm_ratios = []
        for el, wr in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
            if confs[el] > KPT_CONF and confs[wr] > KPT_CONF:
                line = (kpts[el] * (1 - alphas) + kpts[wr] * alphas).astype(int)
                pts = (line[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
                inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
                pts = pts[inside]
                if len(pts):
                    arm_ratios.append(skin[pts[:, 1], pts[:, 0]].mean())
        # Forearms hidden at this angle -> stays None (unknown), never assumed OK
        if arm_ratios:
            out["full_sleeves"] = bool(np.mean(arm_ratios) < 0.25)

        # 2. Gloves: skin ratio in a square patch around each visible wrist
        r = max(8, int(min(w, h) * 0.05))
        hand_ratios = []
        for wr in (L_WRIST, R_WRIST):
            if confs[wr] > KPT_CONF:
                x, y = int(kpts[wr][0]), int(kpts[wr][1])
                patch = skin[max(0, y - r):min(h, y + r), max(0, x - r):min(w, x + r)]
                if patch.size:
                    hand_ratios.append(patch.mean())
        if hand_ratios:
            out["gloves"] = bool(np.mean(hand_ratios) < 0.20)

        return out
