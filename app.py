import os
from collections import Counter
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.classical_cv import detect_classical
from src.yolo_detector import CLASS_COLORS, DEFECT_CLASSES, detect_yolo, load_model

MODEL_PATH = "best.pt"
YOLO_CONF = 0.25
CLASSIC_INNER_SCALE = 1.20
CLASSIC_OUTER_SCALE = 1.78

CLASS_NAMES = [
    "casting_with_burr",
    "crack",
    "pit",
    "polished_casting",
    "scratch",
    "stain",
    "unpolished_casting",
]

st.set_page_config(
    page_title="Döküm Parçası Hata Tespiti",
    layout="wide",
)


@st.cache_resource
def get_yolo_model(model_path: str):
    return load_model(model_path)


def infer_ground_truth_from_name(filename: str):
    name = filename.lower()
    if name.startswith("cast_def"):
        return True
    if name.startswith("cast_ok"):
        return False
    return None


def find_label_path(image_filename: str):
    stem = os.path.splitext(image_filename)[0] + ".txt"
    candidate_dirs = [
        os.path.join("dataset", "test", "labels"),
        os.path.join("test_dataset", "labels"),
        os.path.join("test_dataset", "test", "labels"),
        os.path.join("dataset", "valid", "labels"),
        os.path.join("dataset", "train", "labels"),
    ]
    for folder in candidate_dirs:
        lbl_path = os.path.join(folder, stem)
        if os.path.exists(lbl_path):
            return lbl_path
    return None


def draw_ground_truth(img_bgr: np.ndarray, lbl_path: str):
    out_img = img_bgr.copy()
    h, w = out_img.shape[:2]
    gt_defects = []

    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))
            x_c, y_c, bw, bh = map(float, parts[1:5])

            if not (0 <= cls_id < len(CLASS_NAMES)):
                continue

            label = CLASS_NAMES[cls_id]
            if label not in DEFECT_CLASSES:
                continue

            gt_defects.append(label)

            x1 = max(0, int((x_c - bw / 2) * w))
            y1 = max(0, int((y_c - bh / 2) * h))
            x2 = min(w - 1, int((x_c + bw / 2) * w))
            y2 = min(h - 1, int((y_c + bh / 2) * h))

            color = CLASS_COLORS.get(label, (0, 0, 255))
            cv2.rectangle(out_img, (x1, y1), (x2, y2), color, 2)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out_img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                out_img,
                label,
                (x1 + 2, max(th, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    gt_is_def = len(gt_defects) > 0
    return out_img, gt_is_def, gt_defects


st.title("Döküm Parçalarında Karşılaştırmalı Hata Tespiti")
st.caption("Klasik Görüntü İşleme (OpenCV) vs. Derin Öğrenme (YOLOv8n)")

if not os.path.exists(MODEL_PATH):
    st.error(f"`{MODEL_PATH}` dosyası ana dizinde bulunamadı.")
    st.stop()

model = get_yolo_model(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Analiz etmek istediğin döküm parçası görselini yükle",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    lbl_path = find_label_path(uploaded_file.name)
    has_gt_boxes = lbl_path is not None

    if has_gt_boxes:
        gt_bgr, gt_def, gt_defects = draw_ground_truth(img_bgr, lbl_path)
    else:
        gt_bgr, gt_defects = None, []
        gt_def = infer_ground_truth_from_name(uploaded_file.name)

    classic_rgb, classic_def, classic_dets, classic_ms = detect_classical(
        img_bgr,
        inner_scale=CLASSIC_INNER_SCALE,
        outer_scale=CLASSIC_OUTER_SCALE,
        show_roi=True,
    )
    yolo_bgr, yolo_def, yolo_defects, yolo_ms = detect_yolo(
        model,
        img_bgr,
        conf=YOLO_CONF,
        show_part_class=False,
    )

    # 1. Görsel karşılaştırma (etiket .txt varsa 3 sütun, yoksa 2 sütun)
    if has_gt_boxes:
        col_gt, col_classic, col_yolo = st.columns(3)

        with col_gt:
            st.subheader("Gerçek Etiket (Ground Truth)")
            st.image(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            if gt_def:
                st.warning(f"Gerçek: DEF (Hatalı) — {len(gt_defects)} kusur")
            else:
                st.success("Gerçek: OK (Sağlam)")

            if gt_defects:
                counts = Counter(gt_defects)
                for lbl, cnt in counts.items():
                    st.write(f"- `{lbl}` ({cnt} adet)")
    else:
        if gt_def is not None:
            gt_text = "DEF (Hatalı)" if gt_def else "OK (Sağlam)"
            st.info(f"**Gerçek Durum (Dosya Etiketi):** {gt_text}")
        col_classic, col_yolo = st.columns(2)

    with col_classic:
        st.subheader("1. Klasik Görüntü İşleme (OpenCV)")
        st.image(classic_rgb, use_container_width=True)
        if classic_def:
            st.error(f"Karar: DEF (Hatalı) — {len(classic_dets)} kusur bulundu")
        else:
            st.success("Karar: OK (Sağlam)")

        if classic_dets:
            counts = Counter(d[4] for d in classic_dets)
            for lbl, cnt in counts.items():
                st.write(f"- `{lbl}` ({cnt} adet)")
                
        st.caption(f"İşlem süresi: {classic_ms:.2f} ms")

    with col_yolo:
        st.subheader("2. Derin Öğrenme (YOLOv8n)")
        st.image(cv2.cvtColor(yolo_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        if yolo_def:
            st.error(f"Karar: DEF (Hatalı) — {len(yolo_defects)} kusur bulundu")
        else:
            st.success("Karar: OK (Sağlam)")

        if yolo_defects:
            for lbl, sc in yolo_defects:
                st.write(f"- `{lbl}` (Güven: **%{sc * 100:.1f}**)")
        
        st.caption(f"İşlem süresi: {yolo_ms:.2f} ms")

    