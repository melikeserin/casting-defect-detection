import time
import cv2
import numpy as np


def detect_classical(
    img_bgr: np.ndarray,
    inner_scale: float = 1.20,
    outer_scale: float = 1.78,
    show_roi: bool = True,
):
    t0 = time.perf_counter()

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 1. Orta koyu boşluğu bul ve elips oturt
    blurred = cv2.GaussianBlur(gray, (5, 5), 0) # yüzeydeki paraztileri yumuşattık
    _, dark_mask = cv2.threshold(blurred, 75, 255, cv2.THRESH_BINARY_INV) #75in altındakiler beyaz, üsttekiler siyah, ortadaki göbeği maskeleyip beyaz yaptık
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # beyaz bölgenin sınırlarını çıkarttık, dış kontür

    valid_contours = [
        cnt for cnt in contours
        if (0.25 * w < cv2.boundingRect(cnt)[0] + cv2.boundingRect(cnt)[2] / 2 < 0.75 * w)
        and (0.25 * h < cv2.boundingRect(cnt)[1] + cv2.boundingRect(cnt)[3] / 2 < 0.75 * h)
    ]

    if valid_contours:
        center_cnt = max(valid_contours, key=cv2.contourArea)
        if len(center_cnt) >= 5:
            (cx, cy), (w_e, h_e), angle = cv2.fitEllipse(center_cnt)
            cx, cy = int(cx), int(cy)
            rx, ry = w_e / 2, h_e / 2
        else:
            (cx, cy), r_c = cv2.minEnclosingCircle(center_cnt)
            cx, cy, rx, ry, angle = int(cx), int(cy), r_c, r_c, 0
    else:
        cx, cy, rx, ry, angle = w // 2, h // 2, w * 0.25, w * 0.25, 0

    # 2. Elips halka maskesi (ROI)
    ax_in = (max(1, int(rx * inner_scale)), max(1, int(ry * inner_scale)))
    ax_out = (max(1, int(rx * outer_scale)), max(1, int(ry * outer_scale)))

    surface_roi = np.zeros_like(gray)
    cv2.ellipse(surface_roi, (cx, cy), ax_out, angle, 0, 360, 255, -1)
    cv2.ellipse(surface_roi, (cx, cy), ax_in, angle, 0, 360, 0, -1)

    # 3. Düzleştirilmiş yüzey farkı (medianBlur)
    smooth_bg = cv2.medianBlur(gray, 21)
    diff = cv2.subtract(smooth_bg, gray)
    _, surf_raw = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
    surf_in_ring = cv2.bitwise_and(surf_raw, surf_raw, mask=surface_roi)

    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    surf_clean = cv2.morphologyEx(surf_in_ring, cv2.MORPH_OPEN, k_small)

    # 4. Kontur şekil filtresi + Kutu çıkarma
    surf_cnts, _ = cv2.findContours(surf_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    annotated_rgb = img_rgb.copy()

    if show_roi:
        cv2.ellipse(annotated_rgb, (cx, cy), ax_in, angle, 0, 360, (0, 200, 0), 1)
        cv2.ellipse(annotated_rgb, (cx, cy), ax_out, angle, 0, 360, (0, 200, 0), 1)

    pad = 4
    for cnt in surf_cnts:
        area = cv2.contourArea(cnt)
        if area < 10:
            continue

        mask_cnt = np.zeros_like(gray)
        cv2.drawContours(mask_cnt, [cnt], -1, 255, -1)
        mean_diff = cv2.mean(diff, mask=mask_cnt)[0]

        if area < 35 and mean_diff < 45:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / hull_area if hull_area > 0 else 0
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        short_s, long_s = min(rw, rh), max(rw, rh)
        aspect_ratio = long_s / (short_s + 1e-5)

        if solidity >= 0.45 and aspect_ratio <= 5.5 and short_s >= 2.0:
            x, y, bw, bh = cv2.boundingRect(cnt)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w - 1, x + bw + pad)
            y2 = min(h - 1, y + bh + pad)

            label = "crack" if aspect_ratio >= 2.2 else "pit"
            detections.append((x1, y1, x2 - x1, y2 - y1, label, area))

            cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                annotated_rgb,
                label,
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    is_defective = len(detections) > 0
    return annotated_rgb, is_defective, detections, elapsed_ms