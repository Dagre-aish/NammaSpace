from pathlib import Path
import cv2
import numpy as np

out = Path(__file__).resolve().parent.parent.parent / "pipeline" / "apriltag_36h11_200mm_A4.png"
adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
# 300 DPI A4: 2480 x 3508 px | 200 mm tag = 2362 px (print at 100% scale, no fit-to-page)
canvas = np.full((3508, 2480), 255, dtype=np.uint8)
tag_px = int(round(200.0 / 25.4 * 300.0))
tag = cv2.aruco.generateImageMarker(adict, 0, tag_px)
y0, x0 = (3508 - tag_px) // 2, (2480 - tag_px) // 2
canvas[y0:y0 + tag_px, x0:x0 + tag_px] = tag
cv2.putText(canvas, "NAMMA SPACE METRIC ANCHOR | APRILTAG 36h11 ID=0 | 200mm (PRINT 100% SCALE)", (140, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
cv2.imwrite(str(out), canvas)
print(f"[OK] Saved printable 200mm A4 AprilTag -> {out}")