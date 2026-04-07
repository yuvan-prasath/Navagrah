# Navagrah — Palm Analysis Engine
# Uses OpenCV to detect and interpret palmistry lines
# Works fully offline — no model download required

import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image

# ── Palmistry line meanings ──────────────────────────────────────────────────

LINE_MEANINGS = {
    "heart_line": {
        "long": {
            "trait":   "Strong & expressive emotional nature",
            "love":    "You love deeply and completely. You wear your heart openly.",
            "marriage":"Likely one significant, lasting relationship. Deeply committed partner.",
        },
        "medium": {
            "trait":   "Balanced emotional nature",
            "love":    "You balance reason and emotion well in relationships.",
            "marriage":"Healthy, stable relationship with clear communication.",
        },
        "short": {
            "trait":   "Self-reliant, emotionally reserved",
            "love":    "You value independence. Love comes on your own terms.",
            "marriage":"You need personal space even in deep relationships.",
        },
        "absent": {
            "trait":   "Highly logical, leads with the mind",
            "love":    "Rational approach to love. Logic over feelings.",
            "marriage":"May struggle with emotional vulnerability initially.",
        }
    },
    "head_line": {
        "long": {
            "trait":   "Highly analytical and focused thinker",
            "career":  "Suited for research, technology, strategy, or academia.",
            "future":  "Strong intellectual growth. Success through depth of expertise.",
        },
        "medium": {
            "trait":   "Practical thinker with creative instincts",
            "career":  "Versatile — succeeds in both technical and people roles.",
            "future":  "Consistent, steady progress through applied thinking.",
        },
        "short": {
            "trait":   "Instinct-driven, fast decision maker",
            "career":  "Entrepreneurship, sales, creative fields suit you well.",
            "future":  "Quick wins but must guard against impulsive decisions.",
        },
        "curved": {
            "trait":   "Creative and imaginative intelligence",
            "career":  "Arts, design, writing, innovation — creativity is your edge.",
            "future":  "Breakthrough success possible through unconventional thinking.",
        }
    },
    "life_line": {
        "long_deep": {
            "trait":   "Exceptional vitality and physical resilience",
            "present": "Currently in a high-energy, productive phase of life.",
            "future":  "Long, active life. Health is your greatest asset.",
        },
        "long_faint": {
            "trait":   "High ambition, but needs to guard energy levels",
            "present": "Active phase but watch for burnout.",
            "future":  "Sustained success if energy is managed wisely.",
        },
        "short": {
            "trait":   "Quality of life over quantity — intense, vivid experiences",
            "present": "Going through a transformative period.",
            "future":  "Major life changes ahead. Adaptability is your strength.",
        },
        "broken": {
            "trait":   "Significant life transitions and reinventions",
            "present": "Currently navigating or approaching a major shift.",
            "future":  "After the break, a stronger and more authentic path awaits.",
        }
    },
    "fate_line": {
        "strong": {
            "trait":   "Clear life purpose, destiny-driven",
            "career":  "Highly career-oriented. Professional success is central to your identity.",
            "future":  "Recognition and achievement come through dedicated, focused effort.",
        },
        "faint": {
            "trait":   "Self-made, carves own path",
            "career":  "Career built through personal initiative, not external guidance.",
            "future":  "Success is earned — no shortcuts, but deeply fulfilling.",
        },
        "absent": {
            "trait":   "Free spirit, not bound by conventional career paths",
            "career":  "Multiple careers or unconventional path. Variety is your strength.",
            "future":  "Freedom and flexibility define your professional journey.",
        },
        "late_start": {
            "trait":   "Career clarity comes after initial struggles",
            "career":  "Slow start but strong finish. Peak career phase in 30s.",
            "future":  "Significant career growth and stability after age 28-32.",
        }
    }
}

# ── Image loading ─────────────────────────────────────────────────────────────

def load_image_from_base64(b64_string: str) -> np.ndarray:
    """Load image from base64 string."""
    # Strip data URL prefix if present
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Please send a valid JPG or PNG.")
    return img

# ── Palm region detection ─────────────────────────────────────────────────────

def detect_palm_region(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Detect the palm/hand region in the image.
    Returns cropped palm image and bounding box info.
    """
    h, w = img.shape[:2]

    # Convert to YCrCb for better skin detection
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

    # Also try HSV skin detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(hsv, (0, 15, 50), (25, 200, 255))

    # Combine both masks
    combined = cv2.bitwise_or(skin_mask, hsv_mask)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Fallback: use center 70% of image as palm region
        margin_x = int(w * 0.15)
        margin_y = int(h * 0.10)
        return img[margin_y:h-margin_y, margin_x:w-margin_x], {
            "x": margin_x, "y": margin_y,
            "w": w - 2*margin_x, "h": h - 2*margin_y,
            "detection": "fallback"
        }

    # Use largest skin contour as palm
    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)

    # Add small padding
    pad = 10
    x = max(0, x - pad)
    y = max(0, y - pad)
    bw = min(w - x, bw + 2*pad)
    bh = min(h - y, bh + 2*pad)

    return img[y:y+bh, x:x+bw], {
        "x": x, "y": y, "w": bw, "h": bh, "detection": "skin"
    }

# ── Line detection ────────────────────────────────────────────────────────────

def detect_lines(palm_img: np.ndarray) -> dict:
    """
    Detect palmistry lines using edge detection + Hough lines.
    Returns raw line statistics per region of the palm.
    """
    h, w = palm_img.shape[:2]
    gray = cv2.cvtColor(palm_img, cv2.COLOR_BGR2GRAY)

    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Edge detection
    edges = cv2.Canny(enhanced, 30, 100)

    # Detect lines via Hough
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi/180,
        threshold=20, minLineLength=int(w * 0.12),
        maxLineGap=int(w * 0.08)
    )

    # ── Divide palm into zones ────────────────────────────────────────────
    # Heart line:  top 25% of palm
    # Head line:   25–50% of palm
    # Life line:   left 40%, full height
    # Fate line:   center vertical strip

    zones = {
        "heart": {"y_min": 0,          "y_max": int(h * 0.30), "x_min": 0,          "x_max": w},
        "head":  {"y_min": int(h*0.25),"y_max": int(h * 0.55), "x_min": 0,          "x_max": w},
        "life":  {"y_min": 0,          "y_max": h,              "x_min": 0,          "x_max": int(w*0.45)},
        "fate":  {"y_min": int(h*0.20),"y_max": h,              "x_min": int(w*0.35),"x_max": int(w*0.65)},
    }

    zone_stats = {z: {"line_count": 0, "total_length": 0, "avg_angle": 0} for z in zones}

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))

            for zone_name, zone in zones.items():
                if (zone["x_min"] <= cx <= zone["x_max"] and
                        zone["y_min"] <= cy <= zone["y_max"]):
                    zone_stats[zone_name]["line_count"] += 1
                    zone_stats[zone_name]["total_length"] += length
                    zone_stats[zone_name]["avg_angle"] += angle

        # Average the angles
        for z in zone_stats:
            if zone_stats[z]["line_count"] > 0:
                zone_stats[z]["avg_angle"] = round(
                    zone_stats[z]["avg_angle"] / zone_stats[z]["line_count"], 1
                )
                zone_stats[z]["total_length"] = round(zone_stats[z]["total_length"], 1)

    return zone_stats, w, h

# ── Line interpretation ───────────────────────────────────────────────────────

def interpret_lines(zone_stats: dict, palm_w: int, palm_h: int) -> dict:
    """
    Convert raw line stats into palmistry interpretations.
    """
    results = {}

    # ── Heart Line ────────────────────────────────────────────────────────
    heart = zone_stats["heart"]
    total_len = heart["total_length"]
    if total_len > palm_w * 0.8:
        heart_type = "long"
    elif total_len > palm_w * 0.4:
        heart_type = "medium"
    elif total_len > 0:
        heart_type = "short"
    else:
        heart_type = "absent"

    results["heart_line"] = {
        "type":        heart_type,
        "strength":    _strength_label(total_len, palm_w),
        **LINE_MEANINGS["heart_line"][heart_type]
    }

    # ── Head Line ─────────────────────────────────────────────────────────
    head = zone_stats["head"]
    total_len = head["total_length"]
    angle = head["avg_angle"]
    if angle > 20:
        head_type = "curved"
    elif total_len > palm_w * 0.7:
        head_type = "long"
    elif total_len > palm_w * 0.35:
        head_type = "medium"
    else:
        head_type = "short"

    results["head_line"] = {
        "type":        head_type,
        "strength":    _strength_label(total_len, palm_w),
        **LINE_MEANINGS["head_line"][head_type]
    }

    # ── Life Line ─────────────────────────────────────────────────────────
    life = zone_stats["life"]
    total_len = life["total_length"]
    count = life["line_count"]
    if total_len > palm_h * 0.7 and count <= 3:
        life_type = "long_deep"
    elif total_len > palm_h * 0.5:
        life_type = "long_faint"
    elif count > 4:
        life_type = "broken"
    else:
        life_type = "short"

    results["life_line"] = {
        "type":        life_type,
        "strength":    _strength_label(total_len, palm_h),
        **LINE_MEANINGS["life_line"][life_type]
    }

    # ── Fate Line ─────────────────────────────────────────────────────────
    fate = zone_stats["fate"]
    total_len = fate["total_length"]
    start_zone = zone_stats["fate"]["line_count"]
    if total_len > palm_h * 0.5:
        fate_type = "strong"
    elif total_len > palm_h * 0.2:
        fate_type = "faint"
    elif total_len > 0:
        fate_type = "late_start"
    else:
        fate_type = "absent"

    results["fate_line"] = {
        "type":        fate_type,
        "strength":    _strength_label(total_len, palm_h),
        **LINE_MEANINGS["fate_line"][fate_type]
    }

    return results

def _strength_label(length: float, reference: float) -> str:
    ratio = length / reference if reference > 0 else 0
    if ratio > 0.7:   return "Strong"
    if ratio > 0.35:  return "Moderate"
    if ratio > 0:     return "Faint"
    return "Not detected"

# ── Main entry point ──────────────────────────────────────────────────────────

def analyze_palm(b64_image: str) -> dict:
    """
    Full palm analysis pipeline.
    Input:  base64 encoded image string
    Output: dict with heart, head, life, fate line readings
    """
    img = load_image_from_base64(b64_image)
    palm_img, bbox = detect_palm_region(img)
    zone_stats, palm_w, palm_h = detect_lines(palm_img)
    interpretation = interpret_lines(zone_stats, palm_w, palm_h)

    return {
        "palm_detected":  bbox["detection"],
        "palm_size":      {"width": palm_w, "height": palm_h},
        "lines":          interpretation
    }
