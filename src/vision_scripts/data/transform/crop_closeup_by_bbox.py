import os
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from numpy.typing import NDArray


_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def crop_closeup_by_bbox_img(
    bgr: NDArray[np.uint8],
    bboxes: list[tuple[int, int, int, int]]
) -> list[NDArray[np.uint8]]:
    crops = []

    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        crop = bgr[y1:y2, x1:x2, :].copy()
        crops.append(crop)

    return crops


def crop_closeup_by_bbox_folder(
    img_root: str,
    export_root: str,
    bboxes: list[tuple[int, int, int, int]]
) -> None:
    for root, subdirs, files in os.walk(img_root):
        for file in files:
            if not file.endswith(_IMG_EXTS):
                continue
            
            stem = Path(file).stem
            suffix = Path(file).suffix
            img_p = os.path.join(root, file)
            rel_p = os.path.relpath(img_p, img_root)
            rel_dir = os.path.dirname(rel_p)
            export_dir = os.path.join(export_root, rel_dir)

            os.makedirs(export_dir, exist_ok = True)

            bgr = cv2.imread(img_p)
            crops = crop_closeup_by_bbox_img(bgr, bboxes)

            for i, crop in enumerate(crops):
                crop_name = f"{stem}_crop{i}{suffix}"
                export_p = os.path.join(export_dir, crop_name)
                cv2.imwrite(export_p, crop)