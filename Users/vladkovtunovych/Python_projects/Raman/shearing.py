#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ІНСТРУКЦІЯ:
1) python fix_square.py photo.jpeg
2) У вікні зображення клацни ЛКМ по 4 кутах квадрата (у будь-якому порядку).
   - ПКМ або клавіша 'u' — скасувати останню точку.
   - 'r' — очистити всі точки.
3) Після 4 кліків побачиш випрямлений квадрат. 
   - 's' — зберегти результат (за замовчуванням автозберігає).
   - 'q' або Esc — вийти.

Поради macOS:
- Встанови:  pip install opencv-python
- Якщо вікно не активне для кліків — клацни по ньому мишкою.
"""

import sys
import cv2
import numpy as np
from pathlib import Path

# -------- Параметри виходу --------
SQUARE_SIDE = 2500  # пікселів у результаті (500x500). Можна змінити.
OUT_NAME_SUFFIX = "_square"

# ----------------------------------

def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Впорядковує 4 точки у порядку: [UL, UR, LL, LR]
    (upper-left, upper-right, lower-left, lower-right)
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)         # x+y
    diff = np.diff(pts, axis=1) # y-x

    rect[0] = pts[np.argmin(s)]       # UL: найменша сума
    rect[3] = pts[np.argmax(s)]       # LR: найбільша сума
    rect[1] = pts[np.argmin(diff)]    # UR: найменша різниця (y-x)
    rect[2] = pts[np.argmax(diff)]    # LL: найбільша різниця
    return rect

def draw_points(img_show, points):
    for i, (x, y) in enumerate(points):
        cv2.circle(img_show, (int(x), int(y)), 6, (0, 0, 255), -1)
        cv2.putText(img_show, f"{i+1}", (int(x)+8, int(y)-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)
    if len(points) >= 2:
        for i in range(len(points)-1):
            cv2.line(img_show, tuple(points[i].astype(int)), tuple(points[i+1].astype(int)), (0,0,255), 2)
    if len(points) == 4:
        cv2.line(img_show, tuple(points[3].astype(int)), tuple(points[0].astype(int)), (0,0,255), 2)

def warp_to_square(img, pts, side=SQUARE_SIDE):
    pts = np.asarray(pts, dtype=np.float32)
    rect = order_points(pts)
    dst = np.float32([[0, 0], [side, 0], [0, side], [side, side]])
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img, M, (side, side))
    return warped

def main():
    if len(sys.argv) < 2:
        print("Використання: python fix_square.py photo.jpeg")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print(f"Файл не знайдено: {img_path}")
        sys.exit(1)

    img = cv2.imread(str(img_path))
    if img is None:
        print("Не вдалося зчитати зображення.")
        sys.exit(1)

    window = "Клікни 4 кути (ЛКМ). 'u' — undo, 'r' — reset, 'q' — вихід"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    points = []

    def on_mouse(event, x, y, flags, param):
        nonlocal points
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 4:
                points.append(np.array([x, y], dtype=np.float32))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                points.pop()

    cv2.setMouseCallback(window, on_mouse)

    saved_once = False
    out_path = img_path.with_stem(img_path.stem + OUT_NAME_SUFFIX).with_suffix(".jpg")

    while True:
        show = img.copy()
        # Інфо/підказка
        cv2.rectangle(show, (0,0), (show.shape[1], 40), (0,0,0), -1)
        cv2.putText(show, "ЛКМ: додати точку | ПКМ/u: undo | r: reset | q/Esc: вихід",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

        draw_points(show, points)

        cv2.imshow(window, show)
        key = cv2.waitKey(20) & 0xFF

        if key in (27, ord('q')):  # Esc або q
            break
        if key == ord('u'):
            if points:
                points.pop()
        if key == ord('r'):
            points = []

        if len(points) == 4:
            warped = warp_to_square(img, points, SQUARE_SIDE)
            cv2.imshow("Випрямлено (s — зберегти)", warped)

            # Автозбереження один раз (можна відключити, якщо не потрібно)
            if not saved_once:
                cv2.imwrite(str(out_path), warped)
                print(f"[OK] Автозбережено: {out_path}")
                saved_once = True

            k2 = cv2.waitKey(0) & 0xFF
            if k2 == ord('s'):
                cv2.imwrite(str(out_path), warped)
                print(f"[OK] Збережено: {out_path}")
            elif k2 in (27, ord('q')):
                break
            # Після перегляду — можна продовжити вибір точок заново
            points = []
            saved_once = False
            cv2.destroyWindow("Випрямлено (s — зберегти)")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()