import argparse
import shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS = ROOT / "pipeline" / "models"


def run_pass(img_dir: Path, mode: str, colmap_masks: Path | None, brush_masks: Path | None, quarantine: Path | None, blur_pii: bool, use_sam2: bool, conf: float):
    from ultralytics import YOLO

    MODELS.mkdir(parents=True, exist_ok=True)
    yolo_w = MODELS / "yolo11m-seg.pt"
    model = YOLO(str(yolo_w) if yolo_w.exists() else "yolo11m-seg.pt")
    if not yolo_w.exists() and Path("yolo11m-seg.pt").exists():
        shutil.move("yolo11m-seg.pt", str(yolo_w))

    sam_model = None
    if use_sam2:
        try:
            from ultralytics import SAM
            sam_w = MODELS / "sam2.1_b.pt"
            sam_model = SAM(str(sam_w) if sam_w.exists() else "sam2.1_b.pt")
            if not sam_w.exists() and Path("sam2.1_b.pt").exists():
                shutil.move("sam2.1_b.pt", str(sam_w))
            print(f"[SAM2.1] Active for pixel-exact person mask refinement ({sam_w})")
        except Exception as e:
            print(f"[SAM2.1] Unavailable ({e}); continuing cleanly with YOLO11m-seg.")

    face_cascade = None
    if blur_pii:
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml.exists():
            face_cascade = cv2.CascadeClassifier(str(xml))

    if colmap_masks:
        colmap_masks.mkdir(parents=True, exist_ok=True)
    if brush_masks:
        brush_masks.mkdir(parents=True, exist_ok=True)
    if quarantine:
        quarantine.mkdir(parents=True, exist_ok=True)

    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    print(f"[PRIVACY] mode={mode} | sam2={sam_model is not None} | images={len(imgs)} | blur_pii={blur_pii}")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    person_frames = masked_cnt = quarantined_cnt = blurred_cnt = 0

    for idx, p in enumerate(imgs, 1):
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        res = model.predict(im, classes=[0], conf=conf, verbose=False)[0]
        has_person = res.boxes is not None and len(res.boxes) > 0

        if has_person:
            person_frames += 1

        if mode == "quarantine" and has_person and quarantine is not None:
            shutil.move(str(p), str(quarantine / p.name))
            quarantined_cnt += 1
            continue

        keep_mask = np.full((h, w), 255, dtype=np.uint8)
        if mode == "mask" and has_person:
            person_union = np.zeros((h, w), dtype=np.uint8)
            used_sam = False
            if sam_model is not None:
                try:
                    bboxes = res.boxes.xyxy.cpu().numpy().tolist()
                    sres = sam_model.predict(im, bboxes=bboxes, verbose=False)[0]
                    if sres.masks is not None and len(sres.masks.data) > 0:
                        for m in sres.masks.data.cpu().numpy():
                            m_u8 = (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
                            person_union = cv2.bitwise_or(person_union, m_u8)
                        used_sam = True
                except Exception:
                    used_sam = False
            if not used_sam:
                if res.masks is not None and len(res.masks.data) > 0:
                    for m in res.masks.data.cpu().numpy():
                        m_u8 = (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
                        person_union = cv2.bitwise_or(person_union, m_u8)
                else:
                    for b in res.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, b)
                        cv2.rectangle(person_union, (x1, y1), (x2, y2), 255, -1)

            person_union = cv2.dilate(person_union, kernel, iterations=1)
            keep_mask[person_union > 0] = 0
            masked_cnt += 1

        if colmap_masks is not None:
            cv2.imwrite(str(colmap_masks / f"{p.name}.png"), keep_mask)
        if brush_masks is not None:
            cv2.imwrite(str(brush_masks / f"{p.stem}.png"), keep_mask)

        if face_cascade is not None:
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(28, 28))
            if len(faces) > 0:
                for (fx, fy, fw, fh) in faces:
                    roi = im[fy:fy + fh, fx:fx + fw]
                    im[fy:fy + fh, fx:fx + fw] = cv2.GaussianBlur(roi, (51, 51), 0)
                    blurred_cnt += 1
                cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 97])

        if idx % 50 == 0 or idx == len(imgs):
            print(f"  [{idx}/{len(imgs)}] person_frames={person_frames}, masked={masked_cnt}, blurred={blurred_cnt}")

    print(f"[OK] Privacy pass complete: {person_frames}/{len(imgs)} person frames | masked={masked_cnt} | quarantined={quarantined_cnt} | blurred={blurred_cnt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("img_dir")
    ap.add_argument("--mode", choices=["mask", "quarantine"], default="mask")
    ap.add_argument("--colmap-masks", default="")
    ap.add_argument("--brush-masks", default="")
    ap.add_argument("--quarantine-dir", default="")
    ap.add_argument("--blur-pii", action="store_true")
    ap.add_argument("--sam2", action="store_true")
    ap.add_argument("--conf", type=float, default=0.35)
    a = ap.parse_args()
    run_pass(
        Path(a.img_dir),
        a.mode,
        Path(a.colmap_masks) if a.colmap_masks else None,
        Path(a.brush_masks) if a.brush_masks else None,
        Path(a.quarantine_dir) if a.quarantine_dir else None,
        a.blur_pii,
        a.sam2,
        a.conf,
    )