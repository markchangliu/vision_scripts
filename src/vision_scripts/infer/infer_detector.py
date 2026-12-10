from __future__ import annotations

import os
import sys
from pathlib import Path

import json
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

import vision_scripts.types as tp
from vision_scripts.visualize import (
    visualize_det_result,
    _imread_unicode, 
    _imwrite_unicode
)


# ---------------------------------------------------------------------------
# Labelme JSON 构建
# ---------------------------------------------------------------------------
def _build_labelme_dict(
    image_filename: str,
    img_h: int,
    img_w: int,
    bboxes: NDArray[np.integer],
    confs: NDArray[np.floating],
    label_names: list[str]
) -> dict:
    """
    构建 labelme 格式的 JSON 字典。

    Args:
        image_filename: 图片文件名（仅文件名，不含路径）
        img_h:          图片高度
        img_w:          图片宽度
        bboxes:         shape (N, 4), x1y1x2y2
        confs:          shape (N,), 置信度

    Returns:
        labelme 格式的字典
    """
    shapes = []
    for i in range(len(bboxes)):
        label_name = label_names[i]
        x1, y1, x2, y2 = bboxes[i]
        shape = {
            "label": label_name,
            "points": [
                [float(x1), float(y1)],
                [float(x2), float(y2)],
            ],
            "group_id": None,
            "description": f"confidence: {float(confs[i]):.4f}",
            "shape_type": "rectangle",
            "flags": {},
        }
        shapes.append(shape)

    return {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": img_h,
        "imageWidth": img_w,
    }


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def infer_detector_folders(
    img_root: str,
    detector: tp.DetectorT,
    export_root: str,
    export_vis_flag: bool,
    export_vis_bbox_color: tuple[int, int, int],
    cat_id_name_dict: dict[int, str]
) -> None:
    """
    遍历 img_roots 下的所有图片，用 detector 推理，
    将结果导出为 labelme json 文件，并可选导出可视化图片。

    输出目录结构：
        export_labelme_root/
            <img_root_basename>/
                <relative_path>/
                    XXX.json
        export_vis_root/
            <img_root_basename>/
                <relative_path>/
                    XXX.png

    Returns:
        None
    """
    export_labelme_root = os.path.join(export_root, "labelme")
    export_vis_root = os.path.join(export_root, "vis")

    os.makedirs(export_labelme_root, exist_ok=True)
    if export_vis_flag:
        os.makedirs(export_vis_root, exist_ok=True)

    stats = {"images": 0, "bboxes": 0, "fail_read": 0, "fail_infer": 0, "fail_write": 0}

    # 用 img_root 的目录名作为输出子目录，区分不同来源
    root_basename = os.path.basename(os.path.normpath(img_root))

    for cur_dir, dirnames, filenames in os.walk(img_root):
        # 排序保证遍历顺序稳定
        dirnames.sort()

        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in tp.IMG_EXTS:
                continue

            stats["images"] += 1

            img_path = os.path.join(cur_dir, fname)
            rel_path = os.path.relpath(img_path, img_root)  # 相对于 img_root 的路径

            # ---------- 1. 读取图片 ----------
            img = _imread_unicode(img_path)
            if img is None:
                print(f"[WARN] 图片读取失败，跳过: {img_path}")
                stats["fail_read"] += 1
                continue

            img_h, img_w = img.shape[:2]

            # ---------- 2. 推理 ----------
            try:
                result = detector.detect(img)
            except Exception as e:
                print(f"[WARN] 推理失败，跳过: {img_path} ({e})")
                stats["fail_infer"] += 1
                continue

            bboxes = result["bboxes"]  # (N, 4), x1y1x2y2
            confs = result["confs"]    # (N,)
            cat_ids = result["cat_ids"].item()
            label_names = [cat_id_name_dict[i] for i in cat_ids] 

            if len(bboxes) > 0:
                stats["bboxes"] += len(bboxes)

            # ---------- 3. 构建并导出 labelme json ----------
            stem = os.path.splitext(fname)[0]
            json_rel = os.path.join(os.path.dirname(rel_path), stem + ".json")
            json_out_path = os.path.join(export_labelme_root, root_basename, json_rel)

            labelme_data = _build_labelme_dict(
                image_filename=fname,
                img_h=img_h,
                img_w=img_w,
                bboxes=bboxes,
                confs=confs,
                label_names=label_names
            )

            try:
                os.makedirs(os.path.dirname(json_out_path), exist_ok=True)
                with open(json_out_path, "w", encoding="utf-8") as f:
                    json.dump(labelme_data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] JSON 写入失败: {json_out_path} ({e})")
                stats["fail_write"] += 1
                continue

            # ---------- 4. 可视化导出 ----------
            if export_vis_flag:
                vis_out_path = os.path.join(export_vis_root, root_basename, rel_path)

                if len(bboxes) > 0:
                    vis_img = visualize_det_result(img, result, export_vis_bbox_color)
                else:
                    vis_img = img.copy()

                if not _imwrite_unicode(vis_out_path, vis_img):
                    print(f"[WARN] 可视化图片写入失败: {vis_out_path}")
                    stats["fail_write"] += 1

    # ---------- 统计汇总 ----------
    print("=" * 64)
    print(f"[DONE] 图片总数          : {stats['images']}")
    print(f"       bbox 总数         : {stats['bboxes']}")
    print(f"       读取失败          : {stats['fail_read']}")
    print(f"       推理失败          : {stats['fail_infer']}")
    print(f"       写入失败          : {stats['fail_write']}")
    print(f"       labelme json 导出 : {os.path.abspath(export_labelme_root)}")
    if export_vis_flag:
        print(f"       可视化图片导出    : {os.path.abspath(export_vis_root)}")
    print("=" * 64)