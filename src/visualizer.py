import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional

from src.compliance import SAFE, VIOLATION, UNKNOWN, compliance, item_states

# Color Palette (BGR format)
COLOR_SAFE = (72, 201, 72)      # Green
COLOR_DANGER = (50, 50, 230)    # Red
COLOR_UNKNOWN = (0, 165, 255)   # Amber
COLOR_CYAN = (238, 206, 0)      # Cyan
COLOR_WHITE = (255, 255, 255)
COLOR_DARK_BG = (20, 20, 20)

CLASS_COLORS = {
    "hardhat": (0, 215, 255),       # Gold/Yellow
    "helmet": (0, 215, 255),
    "safety vest": (0, 165, 255),   # Bright Orange
    "vest": (0, 165, 255),
    "gloves": (200, 100, 200),      # Purple/Magenta
    "no-hardhat": (40, 40, 220),
    "no_helmet": (40, 40, 220),
    "no-safety vest": (40, 40, 220),
}

STATUS_COLORS = {SAFE: COLOR_SAFE, VIOLATION: COLOR_DANGER, UNKNOWN: COLOR_UNKNOWN}

def draw_corner_rect(img: np.ndarray, bbox: Tuple[int, int, int, int], color: Tuple[int, int, int], thickness: int = 2, corner_len: int = 15):
    """Draw a modern rounded/corner-style bounding box."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    
    # Top-Left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, thickness, cv2.LINE_AA)
    # Top-Right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, thickness, cv2.LINE_AA)
    # Bottom-Left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, thickness, cv2.LINE_AA)
    # Bottom-Right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, thickness, cv2.LINE_AA)

def draw_hud(img: np.ndarray, title: str, stats: Dict[str, Any]):
    """Draw a surveillance dashboard overlay on top-left of frame."""
    hud_w = 350
    hud_h = 42 + len(stats) * 26
    
    # Darken only the HUD area (copying the whole 1080p frame every time was wasteful)
    roi = img[15:15 + hud_h, 15:15 + hud_w]
    roi[:] = (roi * 0.22 + np.array(COLOR_DARK_BG) * 0.78).astype(np.uint8)
    
    cv2.rectangle(img, (15, 15), (15 + hud_w, 15 + hud_h), (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, title, (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_WHITE, 2, cv2.LINE_AA)
    cv2.line(img, (25, 46), (15 + hud_w - 10, 46), (120, 120, 120), 1)
    
    y = 70
    for key, val in stats.items():
        cv2.putText(img, f"{key}:", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        
        val_str = str(val)
        val_color = COLOR_WHITE
        if "Violation" in key and isinstance(val, int) and val > 0:
            val_color = COLOR_DANGER
        elif "Unknown" in key and isinstance(val, int) and val > 0:
            val_color = COLOR_UNKNOWN
        elif "Compliance" in key:
            val_color = COLOR_SAFE
            
        cv2.putText(img, val_str, (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, val_color, 2, cv2.LINE_AA)
        y += 26

def _badge(state: Optional[bool]) -> str:
    return "?" if state is None else ("OK" if state else "NO")


def draw_person_track(img: np.ndarray, track_id: int, bbox: Tuple[int, int, int, int],
                      ppe_status: Dict[str, Optional[bool]]):
    """Draw a tracked person with ByteTrack ID and the 3 mandatory PPE badges (Helmet, full Sleeves, Gloves).
    Badge '?' = not visible from this angle; the person is UNKNOWN (amber) until it is seen."""
    x1, y1, x2, y2 = bbox
    states = item_states(ppe_status)
    status_label = compliance(ppe_status)
    box_color = STATUS_COLORS[status_label]

    draw_corner_rect(img, (x1, y1, x2, y2), box_color, thickness=2)
    header_text = f"ID: #{track_id} [{status_label}]"
    
    (tw, th), _ = cv2.getTextSize(header_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    cv2.rectangle(img, (x1, max(0, y1 - 24)), (x1 + tw + 10, y1), box_color, -1)
    cv2.putText(img, header_text, (x1 + 5, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    
    # Badges for the 3 mandatory items: Helmet, full Sleeves, Gloves
    badges = [
        f"H:{_badge(states['helmet'])}",
        f"SL:{_badge(states['sleeves'])}",
        f"GL:{_badge(states['gloves'])}"
    ]
    badge_str = " | ".join(badges)
    
    (bw, bh), _ = cv2.getTextSize(badge_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    bg_y = y1 + 18 if (y1 + 25 < y2) else y2 + 18
    cv2.rectangle(img, (x1, bg_y - 14), (x1 + bw + 8, bg_y + 4), COLOR_DARK_BG, -1)
    cv2.putText(img, badge_str, (x1 + 4, bg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

def draw_ppe_item(img: np.ndarray, label: str, conf: float, bbox: Tuple[int, int, int, int]):
    """Draw a detected PPE item bounding box."""
    x1, y1, x2, y2 = bbox
    color = CLASS_COLORS.get(label.lower(), COLOR_CYAN)
    
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    tag = f"{label} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
    cv2.putText(img, tag, (x1 + 3, max(th, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
