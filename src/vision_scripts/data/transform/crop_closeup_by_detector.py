from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Union, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_scripts.types import DetectorT, DetectResultT


# 视为图片的扩展名集合（小写）
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


_ExpandRatioT: TypeAlias = tuple[float, float, float, float]


def crop_by_detector_image(
    detector: "DetectorT",
    img_path: str,
    export_dir: str,
    img_stem: str,
    img_ext: str,
    expand_crop_ratio: Union[_ExpandRatioT, None]
) -> None:
    """对单张图片进行检测并把每个 bbox 裁剪保存。

    命名规则: {img_stem}_crop{crop_id}.{img_ext}，crop_id 从 0 开始，
    顺序与 detector 返回的 bboxes 顺序一致。
    """
    img = cv2.imread(img_path)
    if img is None:
        # 读图失败（损坏 / 格式不支持等），直接跳过
        return

    result = detector.detect(img)
    if len(result) == 0:
        return

    os.makedirs(export_dir, exist_ok=True)

    h, w = img.shape[:2]
    for crop_id, bbox in enumerate(result.bboxes):
        x1, y1, x2, y2 = map(int, bbox.tolist())

        # 越界裁剪到图像范围内
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            # 退化 / 非法 bbox，丢弃
            continue
        
        if expand_crop_ratio is not None:
            x1_r, y1_r, x2_r, y2_r = expand_crop_ratio
            y1 = int(max(0, y1 - h * y1_r))
            y2 = int(min(w, y2 + h * y2_r))
            x1 = int(max(0, x1 - w * x1_r))
            x2 = int(min(w, x2 + w * x2_r))

        crop = img[y1:y2, x1:x2]
        crop_name = f"{img_stem}_crop{crop_id}{img_ext}"
        crop_path = os.path.join(export_dir, crop_name)
        cv2.imwrite(crop_path, crop)


def crop_by_detector_folder(
    detector: "DetectorT",
    img_root: str,
    export_root: str,
    expand_crop_ratio: Union[_ExpandRatioT, None]
) -> None:
    """遍历 img_root 下所有图片，用 detector 检测后按 bbox 裁剪并保存到 export_root。

    - 目录结构在 export_root 下按 img_root 的相对路径镜像保留。
    - 非图片文件会被忽略（按 IMAGE_EXTS 判断）。
    """
    img_root = os.path.abspath(img_root)
    export_root = os.path.abspath(export_root)

    for dirpath, _dirnames, filenames in os.walk(img_root):
        # 计算当前目录相对于 img_root 的路径，用于在 export_root 下镜像
        rel_dir = os.path.relpath(dirpath, img_root)
        if rel_dir == ".":
            export_dir = export_root
        else:
            export_dir = os.path.join(export_root, rel_dir)

        for filename in filenames:
            stem, ext = os.path.splitext(filename)
            if ext.lower() not in IMAGE_EXTS:
                continue

            img_path = os.path.join(dirpath, filename)
            crop_by_detector_image(
                detector=detector,
                img_path=img_path,
                export_dir=export_dir,
                img_stem=stem,
                img_ext=ext,
                expand_crop_ratio=expand_crop_ratio
            )
