from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_scripts.types import IMG_EXTS, SegmentResultT, DetectResultT


# ---------------------------------------------------------------------------
# IO 工具（兼容中文 / 特殊字符路径）
# ---------------------------------------------------------------------------
def _imread_unicode(path: str) -> Optional[np.ndarray]:
    """支持任意路径的图片读取"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _imwrite_unicode(path: str, img: np.ndarray) -> bool:
    """支持任意路径的图片写入，自动创建父目录"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1]
    if ext.lower() not in IMG_EXTS:
        ext = ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return bool(ok)


# ---------------------------------------------------------------------------
# 自适应线宽
# ---------------------------------------------------------------------------
def _auto_thickness(h: int, w: int,
                    ratio: float = 0.0035,
                    min_lw: int = 1,
                    max_lw: int = 12) -> int:
    """按图片对角线比例自动计算 bbox 线宽"""
    diag = (h ** 2 + w ** 2) ** 0.5
    lw = int(round(diag * ratio))
    return max(min_lw, min(max_lw, lw))


# ---------------------------------------------------------------------------
# 可视化函数（独立）
# ---------------------------------------------------------------------------
def visualize_det_result(
    img: np.ndarray,
    det_result: DetectResultT,
    bbox_color: tuple[int, int, int],
) -> np.ndarray:
    """
    在图片上绘制 bbox 并返回可视化结果（不绘制标签名）。

    Args:
        img:    BGR 图片, shape (H, W, 3)
        bboxes: shape (N, 4), x1y1x2y2 格式
        color:  BGR 颜色 tuple

    Returns:
        绘制了 bbox 的图片副本
    """
    vis = img.copy()
    h, w = vis.shape[:2]
    lw = _auto_thickness(h, w)

    bboxes = det_result["bboxes"]

    for i in range(len(bboxes)):
        x1, y1, x2, y2 = int(bboxes[i, 0]), int(bboxes[i, 1]), int(bboxes[i, 2]), int(bboxes[i, 3])
        cv2.rectangle(vis, (x1, y1), (x2, y2), bbox_color, lw, cv2.LINE_AA)

    return vis


def _save_image(image: NDArray[np.uint8], path: str) -> None:
    """保存图片，并自动创建父目录。"""
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)

    ok = cv2.imwrite(str(p), image)
    if not ok:
        raise RuntimeError(f"Failed to save image to: {p}")


def _adaptive_draw_params(height: int, width: int) -> tuple[int, float, int]:
    """
    根据图片大小自动计算：
    - bbox 线宽
    - conf 字体缩放
    - conf 字体线宽
    """
    base = min(height, width)

    # 可以根据个人喜好调整这两个除数。
    # 例如图片越大，线宽和字体自然越大。
    bbox_thickness = max(1, int(round(base / 350)))
    font_scale = max(0.35, base / 1000)
    text_thickness = max(1, int(round(font_scale * 2)))

    return bbox_thickness, font_scale, text_thickness


def visualize_segm_result(
    bgr: NDArray[np.uint8],
    segm_result: SegmentResultT,
    export_p: str,
    color_bgr_code: tuple[int, int, int],
    mask_transparency: float,
) -> None:
    """
    可视化实例分割结果。

    Parameters
    ----------
    bgr : NDArray[np.uint8]
        原始 BGR 图像，shape 通常为 (H, W, 3)。
    segm_result : SegmentResultT
        实例分割结果。
    export_p : str
        导出图片路径。
    color_bgr_code : tuple[int, int, int]
        mask、bbox、conf 使用的 BGR 颜色。
    mask_transparency : float
        mask 透明度，范围 0~1。
        0 表示 mask 完全不透明；
        1 表示 mask 完全透明。
    """

    # ----------------------
    # 1. 图像格式检查
    # ----------------------
    if bgr.ndim == 2:
        # 灰度图转 BGR
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 1:
        # 单通道转 BGR
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(
            f"bgr must be a HWC image with 1 or 3 channels, got shape={bgr.shape}"
        )

    height, width = bgr.shape[:2]
    vis = bgr.copy()

    # ----------------------
    # 2. 结果数组规范化
    # ----------------------
    masks = np.asarray(segm_result["masks"])
    if masks.ndim == 2:
        # 单个 mask 时可能是 (H, W)，补成 (1, H, W)
        masks = masks[None, ...]

    bboxes = np.asarray(segm_result["bboxes"])
    if bboxes.ndim == 1:
        # 单个 bbox 时可能是 (4,)，补成 (1, 4)
        bboxes = bboxes[None, :]

    confs = np.asarray(segm_result["confs"]).reshape(-1)
    cat_ids = np.asarray(segm_result["cat_ids"]).reshape(-1)

    num_instances = len(confs)

    # 空结果直接保存原图
    if num_instances == 0:
        _save_image(vis, export_p)
        return

    if masks.ndim != 3:
        raise ValueError(f"masks must have shape (N, H, W), got {masks.shape}")

    if bboxes.ndim != 2 or bboxes.shape[1] != 4:
        raise ValueError(f"bboxes must have shape (N, 4), got {bboxes.shape}")

    if masks.shape[0] != num_instances:
        raise ValueError(
            f"Number of masks ({masks.shape[0]}) does not match number of confs ({num_instances})"
        )

    if bboxes.shape[0] != num_instances:
        raise ValueError(
            f"Number of bboxes ({bboxes.shape[0]}) does not match number of confs ({num_instances})"
        )

    if cat_ids.size != num_instances:
        raise ValueError(
            f"Number of cat_ids ({cat_ids.size}) does not match number of confs ({num_instances})"
        )

    # ----------------------
    # 3. 颜色和透明度处理
    # ----------------------
    if len(color_bgr_code) != 3:
        raise ValueError(f"color_bgr_code must be (B, G, R), got {color_bgr_code}")

    color = tuple(int(np.clip(c, 0, 255)) for c in color_bgr_code)

    # mask_transparency:
    # 0 -> mask 完全不透明
    # 1 -> mask 完全透明
    transparency = float(np.clip(mask_transparency, 0.0, 1.0))

    bbox_thickness, font_scale, text_thickness = _adaptive_draw_params(height, width)

    # ----------------------
    # 4. 叠加 mask
    # ----------------------
    # 先构造一个只有 mask 区域被染色的 overlay。
    # 非 mask 区域保持原图，这样 blend 后不会影响背景。
    overlay = vis.copy()

    for i in range(num_instances):
        m = masks[i]

        # 兼容非 uint8 mask，例如 bool mask
        if m.dtype != np.uint8:
            m = (np.asarray(m) > 0).astype(np.uint8) * 255

        # 如果 mask 尺寸和图像不一致，则最近邻 resize
        if m.shape != (height, width):
            m = cv2.resize(
                m,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )

        overlay[m > 0] = color

    # transparency = 1 时 mask 完全透明，不需要混合
    if transparency < 1.0:
        # mask 区域:
        # result = transparency * original + (1 - transparency) * color
        #
        # 非 mask 区域:
        # overlay == original，所以 result == original
        vis = cv2.addWeighted(
            vis,
            transparency,
            overlay,
            1.0 - transparency,
            0.0,
        )

    # ----------------------
    # 5. 画 bbox 和 conf
    # ----------------------
    pad = max(2, int(round(min(height, width) * 0.005)))

    for i in range(num_instances):
        x1, y1, x2, y2 = (int(v) for v in bboxes[i][:4])

        # 防止坐标顺序反了
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        # 裁剪到图像范围内
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        # 无效框跳过
        if x2 <= x1 or y2 <= y1:
            continue

        # 画 bbox，实线
        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            color,
            bbox_thickness,
            lineType=cv2.LINE_AA,
        )

        # 这里默认显示：类别 ID + 置信度
        # 如果只想显示 conf，可以改成：
        # label = f"{float(confs[i]):.2f}"
        label = f"{float(confs[i]):.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_thickness,
        )

        # 默认把文字放在 bbox 上方
        text_x = x1
        text_y = y1 - pad

        # 如果上方空间不够，就放到 bbox 下方
        if text_y - text_h < 0:
            text_y = y2 + text_h + pad

        # 防止文字超出图像边界
        text_x = max(0, min(text_x, width - text_w - 2))
        text_y = max(text_h, min(text_y, height - 2))

        # 画 conf 文本，实线
        cv2.putText(
            vis,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            text_thickness,
            lineType=cv2.LINE_AA,
        )

    # ----------------------
    # 6. 保存
    # ----------------------
    _save_image(vis, export_p)