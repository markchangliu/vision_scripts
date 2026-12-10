from __future__ import annotations

import os
import sys
from pathlib import Path

import json
import base64
from typing import Union

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_scripts.types import SegmenterT, SegmentResultT


_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def _mask_to_polygons(mask: NDArray[np.uint8]) -> list[list[list[float]]]:
    """把单张 0/255 mask 转成 labelme 可用的多边形点列表。"""
    mask_copy = np.ascontiguousarray(mask, dtype=np.uint8)
    cnt_result = cv2.findContours(
        mask_copy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    # 兼容 OpenCV 3.x (返回 3 个值) 与 4.x (返回 2 个值)
    contours = cnt_result[-2] if len(cnt_result) == 3 else cnt_result[0]
    polygons: list[list[list[float]]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        pts = contour.reshape(-1, 2).tolist()
        polygons.append([[float(p[0]), float(p[1])] for p in pts])
    return polygons


def infer_segmenter_folders_to_labelme(
    img_root: str,
    export_labelme_root: str,
    segmenter: SegmenterT,  
    export_root: str,
    export_vis_flag: bool,
    export_vis_poly_color: tuple[int, int, int],
    export_vis_poly_transparency: float,
    export_vis_bbox_color: tuple[int, int, int],
    export_vis_root: str,
    export_mask_img_flag: bool,
    cat_id_name_dict: dict[int, str],
) -> None:
    """遍历多个图片根目录做实例分割推理，结果导出为 labelme json，并可选导出可视化。"""

    export_labelme_root = os.path.join(export_root, "labelme")
    export_vis_root = os.path.join(export_root, "vis")
    export_mask_img_root = os.path.join(export_root, "mask")
    
    # 用 img_root 的 basename 作为导出目录下的顶层子目录，保持目录结构
    root_basename = os.path.basename(os.path.normpath(img_root)) or 'root'
    for dirpath, dirnames, filenames in os.walk(img_root):
        dirnames.sort()
        filenames.sort()
        for filename in filenames:
            if os.path.splitext(filename)[1].lower() not in _IMG_EXTS:
                continue
            img_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(img_path, img_root)
            # 镜像路径结构
            labelme_rel = os.path.splitext(rel_path)[0] + '.json'
            labelme_path = os.path.join(
                export_labelme_root, root_basename, labelme_rel
            )
            vis_path = os.path.join(
                export_vis_root, root_basename, rel_path
            )
            # 推理
            result = segmenter.segment(img_path)
            # 读原图（用于尺寸 / 可视化）
            img = cv2.imread(img_path)
            if img is None:
                print(f"[warn] fail to read {img_path}, skip.")
                continue
            img_h, img_w = img.shape[:2]
            # 构造 labelme shapes
            shapes: list[dict] = []
            for i in range(len(result)):
                cat_id = int(result.cat_ids[i])
                conf = float(result.confs[i])
                mask = result.masks[i]  # (H, W), 0/255
                label = cat_id_name_dict.get(cat_id, str(cat_id))
                for pts in _mask_to_polygons(mask):
                    shapes.append({
                        'label': label,
                        'points': pts,
                        'group_id': None,
                        'description': f'conf={conf:.4f}',
                        'shape_type': 'polygon',
                        'flags': {},
                    })

            labelme_obj = {
                'version': '5.5.0',
                'flags': {},
                'shapes': shapes,
                'imagePath': filename,
                'imageData': None,
                'imageHeight': img_h,
                'imageWidth': img_w,
            }
            os.makedirs(os.path.dirname(labelme_path), exist_ok=True)
            with open(labelme_path, 'w', encoding='utf-8') as f:
                json.dump(labelme_obj, f, ensure_ascii=False, indent=2)
            # 可视化
            if export_vis_flag:
                vis_img = img.copy()
                if len(result) > 0:
                    overlay = vis_img.copy()
                    for i in range(len(result)):
                        mask = result.masks[i]
                        cnts_result = cv2.findContours(
                            np.ascontiguousarray(mask, dtype=np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        contours = (
                            cnts_result[-2]
                            if len(cnts_result) == 3
                            else cnts_result[0]
                        )
                        if contours:
                            cv2.fillPoly(
                                overlay, list(contours), export_vis_poly_color
                            )
                    # transparency 越大颜色越浅 → overlay 权重 = 1 - transparency
                    alpha = 1.0 - float(export_vis_poly_transparency)
                    vis_img = cv2.addWeighted(
                        overlay, alpha, vis_img, 1.0 - alpha, 0
                    )
                    
                    # 绘制 bbox (实线，无透明度，绘制在混合后的图像上层以保证清晰)
                    for i in range(len(result)):
                        x1, y1, x2, y2 = map(int, result.bboxes[i])
                        cv2.rectangle(vis_img, (x1, y1), (x2, y2), export_vis_bbox_color, 2)
                
                os.makedirs(os.path.dirname(vis_path), exist_ok=True)
                cv2.imwrite(vis_path, vis_img)

            if export_mask_img_flag:
                if len(result) > 0:
                    for i in range(len(result)):
                        mask = result.masks[i]

                        mask_path = os.path.join(
                            export_mask_img_root, root_basename, rel_path
                        )
                        mask_dir = os.path.dirname(mask_path)
                        stem = Path(filename).stem
                        mask_name = f"{stem}_mask{i}.jpg"
                        mask_path = os.path.join(mask_dir, mask_name)

                        os.makedirs(mask_dir, exist_ok=True)
                        cv2.imwrite(mask_path, mask)
                            