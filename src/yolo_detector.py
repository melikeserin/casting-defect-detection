import time
import cv2
import numpy as np
from ultralytics import YOLO

DEFECT_CLASSES = {"casting_with_burr", "crack", "pit", "scratch", "stain"} #sadece kusur olanlar

CLASS_COLORS = {
    "casting_with_burr": (0, 0, 255),     # Kırmızı
    "crack": (0, 140, 255),               # Turuncu
    "pit": (255, 0, 255),                 # Mor
    "scratch": (0, 215, 255),             # Sarı
    "stain": (255, 100, 0),               # Mavi
    "polished_casting": (0, 200, 0),      # Yeşil
    "unpolished_casting": (180, 180, 0),  # Açık mavi-yeşil
}


def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def detect_yolo(
    model: YOLO,
    img_bgr: np.ndarray,
    conf: float = 0.25, # tahmin yaparken kullanacağı minimum güven eşiği, yüksek olursa ince kusurlar gider az olursa gürültü artar
    show_part_class: bool = False,
):
    t0 = time.perf_counter()
    res = model.predict(img_bgr, conf=conf, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    out_img = img_bgr.copy()
    names = model.names
    detected_defects = []

    if res.boxes is not None and len(res.boxes) > 0:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            label = names[cls_id]
            is_defect_cls = label in DEFECT_CLASSES

            if is_defect_cls:
                detected_defects.append((label, score))

            if is_defect_cls or show_part_class:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color = CLASS_COLORS.get(label, (0, 0, 255))
                cv2.rectangle(out_img, (x1, y1), (x2, y2), color, 2)

                text = f"{label} {score:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(out_img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
                cv2.putText(
                    out_img,
                    text,
                    (x1 + 2, max(th, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    is_def = len(detected_defects) > 0
    return out_img, is_def, detected_defects, elapsed_ms