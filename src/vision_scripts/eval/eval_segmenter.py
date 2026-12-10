from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray


IMG_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".webp", ".pgm", ".ppm", ".jp2",
}

LABELME_REPORT_DIRS = (
    "labelme_fp",
    "labelme_fn",
    "labelme_tp",
)

VIS_DIRS = (
    "vis_gt_vs_pred",
    "vis_fp",
    "vis_fn",
    "vis_tp",
    "vis_pred",
    "vis_gt",
)

IOU_EPS = 1e-12


# ----------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------
def _imread_unicode(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imwrite_unicode(path: str, img: np.ndarray) -> bool:
    try:
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        ext = os.path.splitext(path)[1]
        if ext.lower() not in IMG_EXTS:
            ext = ".png"

        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False

        buf.tofile(path)
        return True

    except Exception as e:
        print(f"[WARN] 图片写入失败: {path} ({e})")
        return False


def _reset_dir(path: str) -> None:
    if os.path.exists(path):
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    os.makedirs(path, exist_ok=True)


def _normalize_bgr_color(
    color: tuple[int, int, int],
    name: str,
) -> tuple[int, int, int]:
    try:
        if len(color) != 3:
            raise ValueError
        return tuple(int(c) for c in color)
    except Exception:
        raise ValueError(f"{name} 必须是长度为 3 的 BGR tuple，当前为: {color}")


def _auto_thickness(h: int, w: int,
                    ratio: float = 0.0035,
                    min_lw: int = 1,
                    max_lw: int = 12) -> int:
    diag = (h ** 2 + w ** 2) ** 0.5
    lw = int(round(diag * ratio))
    return max(min_lw, min(max_lw, lw))


def visualize_bboxes_on_image(
    img: np.ndarray,
    bboxes: NDArray[np.integer],
    color: tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    """只画 bbox，不画 label。"""
    vis = img.copy()

    if bboxes is None or len(bboxes) == 0:
        return vis

    h, w = vis.shape[:2]
    lw = _auto_thickness(h, w)

    for i in range(len(bboxes)):
        x1 = int(round(float(bboxes[i][0])))
        y1 = int(round(float(bboxes[i][1])))
        x2 = int(round(float(bboxes[i][2])))
        y2 = int(round(float(bboxes[i][3])))

        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, lw, cv2.LINE_AA)

    return vis


# ----------------------------------------------------------------------
# 文件收集
# ----------------------------------------------------------------------
def _collect_image_files(root: str) -> dict[str, tuple[str, str]]:
    mapping: dict[str, tuple[str, str]] = {}

    if not os.path.isdir(root):
        print(f"[WARN] img_root 不存在或不是目录: {root}")
        return mapping

    for cur_dir, dirnames, filenames in os.walk(root):
        dirnames.sort()

        for filename in sorted(filenames):
            stem, ext = os.path.splitext(filename)
            if ext.lower() not in IMG_EXTS:
                continue

            abs_path = os.path.join(cur_dir, filename)
            rel_path = os.path.relpath(abs_path, root)
            rel_key = os.path.join(os.path.dirname(rel_path), stem)

            if rel_key in mapping:
                print(f"[WARN] 同一个 rel_key 对应多张图片，保留第一个: {rel_key}")
                continue

            mapping[rel_key] = (abs_path, rel_path)

    return mapping


def _collect_labelme_json_files(root: str) -> dict[str, str]:
    mapping: dict[str, str] = {}

    if not os.path.isdir(root):
        print(f"[WARN] labelme root 不存在或不是目录: {root}")
        return mapping

    for cur_dir, dirnames, filenames in os.walk(root):
        dirnames.sort()

        for filename in sorted(filenames):
            stem, ext = os.path.splitext(filename)
            if ext.lower() != ".json":
                continue

            abs_path = os.path.join(cur_dir, filename)
            rel_path = os.path.relpath(abs_path, root)
            rel_key = os.path.join(os.path.dirname(rel_path), stem)

            if rel_key in mapping:
                print(f"[WARN] 同一个 rel_key 对应多个 json，保留第一个: {rel_key}")
                continue

            mapping[rel_key] = abs_path

    return mapping


# ----------------------------------------------------------------------
# labelme 解析
# ----------------------------------------------------------------------
def _load_labelme_json(path: Optional[str]) -> Optional[dict]:
    if not path or not os.path.isfile(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            print(f"[WARN] labelme json 格式异常: {path}")
            return None

        return data

    except Exception as e:
        print(f"[WARN] labelme json 解析失败: {path} ({e})")
        return None


def _infer_image_size(
    img: Optional[np.ndarray],
    *labelme_datas: Optional[dict],
) -> tuple[Optional[int], Optional[int]]:
    """返回 (width, height)。优先使用真实图片，其次使用 labelme json 字段。"""
    if img is not None:
        h, w = img.shape[:2]
        return int(w), int(h)

    for data in labelme_datas:
        if not isinstance(data, dict):
            continue

        try:
            w = int(data.get("imageWidth"))
            h = int(data.get("imageHeight"))
            if w > 0 and h > 0:
                return w, h
        except Exception:
            continue

    return None, None


# ----------------------------------------------------------------------
# segmentation shape 数据结构
# ----------------------------------------------------------------------
@dataclass
class SegmentShape:
    label: str
    poly: NDArray[np.float32]                     # (P, 2)
    bbox: tuple[float, float, float, float]       # x1, y1, x2, y2
    shape: dict

    mask: Optional[NDArray[np.bool_]] = None      # cropped binary mask
    area: int = 0
    crop_box: Optional[tuple[int, int, int, int]] = None  # x1, y1, x2, y2


def _extract_shape_polys(data: Optional[dict]) -> list[SegmentShape]:
    """
    从 labelme json 中提取 segmentation polygon。

    - polygon / linestrip: 直接使用 points
    - rectangle: 转成 4 个角点的 polygon
    - point / circle / line: 跳过
    """
    items: list[SegmentShape] = []

    if not isinstance(data, dict):
        return items

    shapes = data.get("shapes", []) or []

    for shape in shapes:
        if not isinstance(shape, dict):
            continue

        label = str(shape.get("label", "")).strip()
        shape_type = str(shape.get("shape_type", "")).lower()

        if shape_type in {"point", "circle", "line"}:
            continue

        points = shape.get("points", []) or []
        if len(points) < 2:
            continue

        try:
            arr = np.asarray(points, dtype=np.float64)
        except Exception:
            continue

        if arr.ndim != 2 or arr.shape[1] < 2:
            continue

        arr = arr[:, :2]

        if not np.isfinite(arr).all():
            continue

        # rectangle 转 polygon
        if shape_type == "rectangle" or (shape_type == "" and len(arr) == 2):
            xmin = float(arr[:, 0].min())
            ymin = float(arr[:, 1].min())
            xmax = float(arr[:, 0].max())
            ymax = float(arr[:, 1].max())

            if xmax <= xmin or ymax <= ymin:
                continue

            poly = np.array(
                [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ],
                dtype=np.float32,
            )
        else:
            if len(arr) < 3:
                continue
            poly = arr.astype(np.float32)

        xmin = float(poly[:, 0].min())
        ymin = float(poly[:, 1].min())
        xmax = float(poly[:, 0].max())
        ymax = float(poly[:, 1].max())

        if xmax <= xmin or ymax <= ymin:
            continue

        items.append(
            SegmentShape(
                label=label,
                poly=poly,
                bbox=(xmin, ymin, xmax, ymax),
                shape=shape,
            )
        )

    return items


def _infer_size_from_shapes(
    *item_lists: list[SegmentShape],
) -> tuple[Optional[int], Optional[int]]:
    """
    如果图片和 json 都没有宽高，则退而根据 polygon 坐标推断一个最小画布尺寸。
    """
    max_x = 0.0
    max_y = 0.0

    for items in item_lists:
        for item in items:
            max_x = max(max_x, item.bbox[2])
            max_y = max(max_y, item.bbox[3])

    if max_x <= 0 or max_y <= 0:
        return None, None

    return int(math.ceil(max_x)), int(math.ceil(max_y))


def _prepare_segment_items(
    items: list[SegmentShape],
    img_w: Optional[int],
    img_h: Optional[int],
) -> list[SegmentShape]:
    """
    将 polygon 光栅化为 cropped binary mask，并过滤掉面积为 0 的 shape。
    """
    prepared: list[SegmentShape] = []

    if not items:
        return prepared

    if img_w is None or img_h is None or img_w <= 0 or img_h <= 0:
        return prepared

    img_w = int(img_w)
    img_h = int(img_h)

    for item in items:
        pts = np.rint(item.poly.astype(np.float64)).astype(np.int64)

        # 防止极端坐标导致 int32 溢出
        pts = np.clip(pts, np.iinfo(np.int32).min, np.iinfo(np.int32).max)

        x1 = max(0, int(pts[:, 0].min()))
        y1 = max(0, int(pts[:, 1].min()))
        x2 = min(img_w, int(pts[:, 0].max()) + 1)
        y2 = min(img_h, int(pts[:, 1].max()) + 1)

        if x2 <= x1 or y2 <= y1:
            continue

        shifted = pts - np.array([[x1, y1]], dtype=np.int64)
        shifted = np.clip(shifted, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
        shifted = shifted.astype(np.int32).reshape(-1, 1, 2)

        mask_u8 = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [shifted], 255)

        mask = mask_u8.astype(bool)
        area = int(np.count_nonzero(mask))

        if area <= 0:
            continue

        item.mask = mask
        item.area = area
        item.crop_box = (x1, y1, x2, y2)

        prepared.append(item)

    return prepared


# ----------------------------------------------------------------------
# mask IoU 与匹配
# ----------------------------------------------------------------------
def _segment_iou_matrix(
    gt_items: list[SegmentShape],
    pred_items: list[SegmentShape],
) -> NDArray[np.float64]:
    """
    返回 shape = (num_gt, num_pred) 的 mask IoU 矩阵。
    使用 cropped mask，避免每个 shape 都保存全图 mask。
    """
    m = len(gt_items)
    n = len(pred_items)
    iou_mat = np.zeros((m, n), dtype=np.float64)

    if m == 0 or n == 0:
        return iou_mat

    for gi, g in enumerate(gt_items):
        if g.mask is None or g.crop_box is None or g.area <= 0:
            continue

        gx1, gy1, gx2, gy2 = g.crop_box

        for pi, p in enumerate(pred_items):
            if p.mask is None or p.crop_box is None or p.area <= 0:
                continue

            px1, py1, px2, py2 = p.crop_box

            ix1 = max(gx1, px1)
            iy1 = max(gy1, py1)
            ix2 = min(gx2, px2)
            iy2 = min(gy2, py2)

            if ix2 <= ix1 or iy2 <= iy1:
                continue

            g_sub = g.mask[iy1 - gy1:iy2 - gy1, ix1 - gx1:ix2 - gx1]
            p_sub = p.mask[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]

            if g_sub.shape != p_sub.shape:
                continue

            inter = int(np.count_nonzero(g_sub & p_sub))
            if inter <= 0:
                continue

            union = g.area + p.area - inter
            if union > 0:
                iou_mat[gi, pi] = inter / union

    return iou_mat


def _match_segment_items(
    gt_items: list[SegmentShape],
    pred_items: list[SegmentShape],
    iou_thr: float,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """
    class-agnostic segmentation 匹配：

    - 一个 gt 可以被多个 pred 命中；
    - 一个 pred 只要命中任意 gt，就算 TP prediction；
    - 一个 gt 只要被任意 pred 命中，就不算 FN。
    """
    iou_mat = _segment_iou_matrix(gt_items, pred_items)
    match_mat = iou_mat >= (iou_thr - IOU_EPS)

    gt_matched = match_mat.any(axis=1)
    pred_matched = match_mat.any(axis=0)

    return gt_matched, pred_matched, match_mat


# ----------------------------------------------------------------------
# segmentation 可视化
# ----------------------------------------------------------------------
def _bboxes_from_segment_items(items: list[SegmentShape]) -> NDArray[np.int32]:
    if not items:
        return np.zeros((0, 4), dtype=np.int32)

    bboxes = np.array([item.bbox for item in items], dtype=np.float64)
    return np.rint(bboxes).astype(np.int32)


def _fill_segment_items(
    vis: np.ndarray,
    items: list[SegmentShape],
    color: tuple[int, int, int],
    opacity: float,
) -> None:
    """
    原地填充一组 polygon。

    opacity = 1 - poly_fill_transparency
    opacity 越大，填充越不透明。
    """
    if opacity <= 0.0 or not items:
        return

    h, w = vis.shape[:2]
    union_mask = np.zeros((h, w), dtype=bool)
    has_mask = False

    for item in items:
        if item.mask is None or item.crop_box is None:
            continue

        x1, y1, x2, y2 = item.crop_box

        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            # 正常情况下 crop_box 已经在图像范围内；
            # 如果尺寸不匹配，则跳过该 shape，避免越界。
            continue

        if x2 <= x1 or y2 <= y1:
            continue

        union_mask[y1:y2, x1:x2] |= item.mask
        has_mask = True

    if not has_mask:
        return

    color_arr = np.array(color, dtype=np.float32)
    pixels = vis[union_mask].astype(np.float32)
    blended = pixels * (1.0 - opacity) + color_arr * opacity
    vis[union_mask] = np.clip(blended, 0, 255).astype(np.uint8)


def _visualize_segment_groups(
    img: np.ndarray,
    groups: list[tuple[list[SegmentShape], tuple[int, int, int]]],
    poly_fill_transparency: float,
) -> np.ndarray:
    """
    按组可视化 segmentation 结果。

    每个 group 为:
        (items, color)

    可视化内容:
        1. polygon 半透明填充
        2. bbox 实线框
    """
    transparency = float(poly_fill_transparency)
    transparency = max(0.0, min(1.0, transparency))
    opacity = 1.0 - transparency

    vis = img.copy()

    # 先填充所有 polygon
    for items, color in groups:
        _fill_segment_items(vis, items, color, opacity)

    # 再画所有 bbox，保证 bbox 不被半透明填充盖住
    for items, color in groups:
        bboxes = _bboxes_from_segment_items(items)
        if len(bboxes) > 0:
            vis = visualize_bboxes_on_image(vis, bboxes, color)

    return vis


# ----------------------------------------------------------------------
# 导出 report labelme json
# ----------------------------------------------------------------------
def _write_report_labelme_segment(
    out_json_path: str,
    image_filename: str,
    img_w: Optional[int],
    img_h: Optional[int],
    items: list[SegmentShape],
) -> bool:
    shapes = []

    for item in items:
        shape = dict(item.shape)

        shape.update({
            "label": item.label,
            "points": [[float(x), float(y)] for x, y in item.poly],
            "shape_type": "polygon",
        })

        shape.setdefault("group_id", None)

        if shape.get("description") is None:
            shape["description"] = ""

        if not isinstance(shape.get("flags"), dict):
            shape["flags"] = {}

        shapes.append(shape)

    payload = {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": int(img_h) if img_h is not None else 0,
        "imageWidth": int(img_w) if img_w is not None else 0,
    }

    try:
        dirname = os.path.dirname(out_json_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return True

    except Exception as e:
        print(f"[WARN] report labelme json 写入失败: {out_json_path} ({e})")
        return False


# ----------------------------------------------------------------------
# 主函数
# ----------------------------------------------------------------------
def eval_segment(
    img_root: str,
    gt_labelme_root: str,
    pred_labelme_root: str,
    iou: float,
    report_root: str,
    vis_fp_color: tuple[int, int, int],
    vis_fn_color: tuple[int, int, int],
    vis_tp_color: tuple[int, int, int],
    poly_fill_transparency: float
) -> None:
    """
    评估 segmentation 结果，并导出 TP / FP / FN 的 labelme json、可视化图片和指标文件。

    可视化规则:
        - vis_gt:
            - 被命中的 GT polygon: vis_tp_color
            - 漏检 FN GT polygon: vis_fn_color
        - vis_pred:
            - 命中 GT 的 Pred polygon: vis_tp_color
            - 误检 FP Pred polygon: vis_fp_color
        - vis_gt_vs_pred:
            - 左图与 vis_gt 相同
            - 右图与 vis_pred 相同
        - vis_tp:
            - 只画 TP prediction
        - vis_fp:
            - 只画 FP prediction
        - vis_fn:
            - 只画 FN ground truth

    所有可视化都同时画:
        - polygon 半透明填充
        - bbox 实线框，bbox 由 polygon 计算得到
    """
    iou_thr = float(iou)
    if not (0.0 <= iou_thr <= 1.0):
        raise ValueError(f"iou 必须在 [0, 1] 之间，当前为: {iou}")

    if not report_root:
        raise ValueError("report_root 不能为空")

    transparency = float(poly_fill_transparency)
    if not (0.0 <= transparency <= 1.0):
        raise ValueError(
            f"poly_fill_transparency 必须在 [0, 1] 之间，当前为: {poly_fill_transparency}"
        )

    fp_color = _normalize_bgr_color(vis_fp_color, "vis_fp_color")
    fn_color = _normalize_bgr_color(vis_fn_color, "vis_fn_color")
    tp_color = _normalize_bgr_color(vis_tp_color, "vis_tp_color")

    os.makedirs(report_root, exist_ok=True)

    # 你问题中的 report_vis 对应这里的 report_vis_root。
    # 默认沿用上一版结构: report_root/vis_*
    # 若想改成 report_root/report_vis/vis_*，可改为:
    # report_vis_root = os.path.join(report_root, "report_vis")
    report_vis_root = report_root

    report_dirs: dict[str, str] = {}

    for name in LABELME_REPORT_DIRS:
        path = os.path.join(report_root, name)
        _reset_dir(path)
        report_dirs[name] = path

    for name in VIS_DIRS:
        path = os.path.join(report_vis_root, name)
        _reset_dir(path)
        report_dirs[name] = path

    img_map = _collect_image_files(img_root)
    gt_map = _collect_labelme_json_files(gt_labelme_root)
    pred_map = _collect_labelme_json_files(pred_labelme_root)

    stats = {
        "images": 0,
        "gt_instances": 0,
        "pred_instances": 0,
        "invalid_gt": 0,
        "invalid_pred": 0,
        "matched_pairs": 0,
        "tp_pred": 0,
        "fp_pred": 0,
        "tp_gt": 0,
        "fn_gt": 0,
        "missing_gt_json": 0,
        "missing_pred_json": 0,
        "img_read_fail": 0,
        "no_size": 0,
        "json_write_fail": 0,
        "vis_write_fail": 0,
        "fail": 0,
    }

    for key in sorted(img_map.keys()):
        img_path, img_rel = img_map[key]
        stats["images"] += 1

        try:
            gt_json_path = gt_map.get(key)
            pred_json_path = pred_map.get(key)

            if gt_json_path is None:
                stats["missing_gt_json"] += 1
            if pred_json_path is None:
                stats["missing_pred_json"] += 1

            gt_data = _load_labelme_json(gt_json_path)
            pred_data = _load_labelme_json(pred_json_path)

            gt_raw = _extract_shape_polys(gt_data)
            pred_raw = _extract_shape_polys(pred_data)

            img = _imread_unicode(img_path)
            if img is None:
                stats["img_read_fail"] += 1
                print(f"[WARN] 图片读取失败，将跳过可视化: {img_path}")

            img_w, img_h = _infer_image_size(img, gt_data, pred_data)

            # 如果图片和 json 都没有尺寸，则尝试用 polygon 坐标推断最小画布尺寸
            if (img_w is None or img_h is None) and (gt_raw or pred_raw):
                img_w, img_h = _infer_size_from_shapes(gt_raw, pred_raw)

            if (img_w is None or img_h is None) and (gt_raw or pred_raw):
                stats["no_size"] += 1
                print(f"[WARN] 无法获取图片尺寸，跳过该图的 mask 匹配: {img_path}")

            gt_items = _prepare_segment_items(gt_raw, img_w, img_h)
            pred_items = _prepare_segment_items(pred_raw, img_w, img_h)

            stats["invalid_gt"] += len(gt_raw) - len(gt_items)
            stats["invalid_pred"] += len(pred_raw) - len(pred_items)

            gt_matched, pred_matched, match_mat = _match_segment_items(
                gt_items=gt_items,
                pred_items=pred_items,
                iou_thr=iou_thr,
            )

            # prediction 侧
            tp_items = [item for item, m in zip(pred_items, pred_matched) if m]
            fp_items = [item for item, m in zip(pred_items, pred_matched) if not m]

            # ground truth 侧
            gt_tp_items = [item for item, m in zip(gt_items, gt_matched) if m]
            fn_items = [item for item, m in zip(gt_items, gt_matched) if not m]

            stats["gt_instances"] += len(gt_items)
            stats["pred_instances"] += len(pred_items)
            stats["matched_pairs"] += int(match_mat.sum())
            stats["tp_pred"] += len(tp_items)
            stats["fp_pred"] += len(fp_items)
            stats["tp_gt"] += len(gt_tp_items)
            stats["fn_gt"] += len(fn_items)

            image_filename = os.path.basename(img_rel)
            report_json_rel = key + ".json"

            # ---------------- labelme_tp ----------------
            if tp_items:
                out_path = os.path.join(report_dirs["labelme_tp"], report_json_rel)
                if not _write_report_labelme_segment(
                    out_json_path=out_path,
                    image_filename=image_filename,
                    img_w=img_w,
                    img_h=img_h,
                    items=tp_items,
                ):
                    stats["json_write_fail"] += 1

            # ---------------- labelme_fp ----------------
            if fp_items:
                out_path = os.path.join(report_dirs["labelme_fp"], report_json_rel)
                if not _write_report_labelme_segment(
                    out_json_path=out_path,
                    image_filename=image_filename,
                    img_w=img_w,
                    img_h=img_h,
                    items=fp_items,
                ):
                    stats["json_write_fail"] += 1

            # ---------------- labelme_fn ----------------
            if fn_items:
                out_path = os.path.join(report_dirs["labelme_fn"], report_json_rel)
                if not _write_report_labelme_segment(
                    out_json_path=out_path,
                    image_filename=image_filename,
                    img_w=img_w,
                    img_h=img_h,
                    items=fn_items,
                ):
                    stats["json_write_fail"] += 1

            # ---------------- 可视化 ----------------
            if img is not None:
                # vis_gt:
                # FN 用 fn_color，被命中的 GT 用 tp_color
                vis_gt_img = _visualize_segment_groups(
                    img=img,
                    groups=[
                        (fn_items, fn_color),
                        (gt_tp_items, tp_color),
                    ],
                    poly_fill_transparency=transparency,
                )

                # vis_pred:
                # FP 用 fp_color，TP prediction 用 tp_color
                vis_pred_img = _visualize_segment_groups(
                    img=img,
                    groups=[
                        (fp_items, fp_color),
                        (tp_items, tp_color),
                    ],
                    poly_fill_transparency=transparency,
                )

                # vis_gt_vs_pred:
                # 左边与 vis_gt 完全一致，右边与 vis_pred 完全一致
                vis_pair_img = np.hstack([vis_gt_img, vis_pred_img])

                if not _imwrite_unicode(
                    os.path.join(report_dirs["vis_gt"], img_rel),
                    vis_gt_img,
                ):
                    stats["vis_write_fail"] += 1

                if not _imwrite_unicode(
                    os.path.join(report_dirs["vis_pred"], img_rel),
                    vis_pred_img,
                ):
                    stats["vis_write_fail"] += 1

                if not _imwrite_unicode(
                    os.path.join(report_dirs["vis_gt_vs_pred"], img_rel),
                    vis_pair_img,
                ):
                    stats["vis_write_fail"] += 1

                # vis_tp: 只画 TP prediction
                if tp_items:
                    vis_tp_img = _visualize_segment_groups(
                        img=img,
                        groups=[
                            (tp_items, tp_color),
                        ],
                        poly_fill_transparency=transparency,
                    )
                    if not _imwrite_unicode(
                        os.path.join(report_dirs["vis_tp"], img_rel),
                        vis_tp_img,
                    ):
                        stats["vis_write_fail"] += 1

                # vis_fp: 只画 FP prediction
                if fp_items:
                    vis_fp_img = _visualize_segment_groups(
                        img=img,
                        groups=[
                            (fp_items, fp_color),
                        ],
                        poly_fill_transparency=transparency,
                    )
                    if not _imwrite_unicode(
                        os.path.join(report_dirs["vis_fp"], img_rel),
                        vis_fp_img,
                    ):
                        stats["vis_write_fail"] += 1

                # vis_fn: 只画 FN ground truth
                if fn_items:
                    vis_fn_img = _visualize_segment_groups(
                        img=img,
                        groups=[
                            (fn_items, fn_color),
                        ],
                        poly_fill_transparency=transparency,
                    )
                    if not _imwrite_unicode(
                        os.path.join(report_dirs["vis_fn"], img_rel),
                        vis_fn_img,
                    ):
                        stats["vis_write_fail"] += 1

        except Exception as e:
            print(f"[WARN] 处理失败，跳过: {img_path} ({e})")
            stats["fail"] += 1
            continue

    orphan_gt = len(set(gt_map.keys()) - set(img_map.keys()))
    orphan_pred = len(set(pred_map.keys()) - set(img_map.keys()))

    if orphan_gt > 0:
        print(f"[WARN] 有 {orphan_gt} 个 GT json 没有对应图片，未参与评估")
    if orphan_pred > 0:
        print(f"[WARN] 有 {orphan_pred} 个 Pred json 没有对应图片，未参与评估")

    # ------------------------------------------------------------------
    # 指标计算
    # ------------------------------------------------------------------
    precision = (
        stats["tp_pred"] / stats["pred_instances"]
        if stats["pred_instances"] > 0
        else 0.0
    )

    recall = (
        stats["tp_gt"] / stats["gt_instances"]
        if stats["gt_instances"] > 0
        else 0.0
    )

    # 与 eval_detect 相同：不考虑 confidence 排序，PR 曲线退化为一个全局点。
    # 这里使用单点插值 AP: mAP = precision * recall。
    mAP = precision * recall

    metrics_path = os.path.join(report_root, "metrics.txt")
    try:
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write(f"precision: {precision:.6f}\n")
            f.write(f"recall: {recall:.6f}\n")
            f.write(f"mAP: {mAP:.6f}\n")
            f.write("\n")
            f.write("# details\n")
            f.write(f"iou_threshold: {iou_thr:.6f}\n")
            f.write(f"num_images: {stats['images']}\n")
            f.write(f"num_gt_instances: {stats['gt_instances']}\n")
            f.write(f"num_pred_instances: {stats['pred_instances']}\n")
            f.write(f"invalid_gt_shapes: {stats['invalid_gt']}\n")
            f.write(f"invalid_pred_shapes: {stats['invalid_pred']}\n")
            f.write(f"tp_predictions: {stats['tp_pred']}\n")
            f.write(f"fp_predictions: {stats['fp_pred']}\n")
            f.write(f"detected_gt_instances: {stats['tp_gt']}\n")
            f.write(f"fn_gt_instances: {stats['fn_gt']}\n")
            f.write(f"matched_pairs: {stats['matched_pairs']}\n")
            f.write(f"missing_gt_json: {stats['missing_gt_json']}\n")
            f.write(f"missing_pred_json: {stats['missing_pred_json']}\n")
            f.write(f"img_read_fail: {stats['img_read_fail']}\n")
            f.write(f"no_size: {stats['no_size']}\n")
            f.write(f"json_write_fail: {stats['json_write_fail']}\n")
            f.write(f"vis_write_fail: {stats['vis_write_fail']}\n")
            f.write(f"fail: {stats['fail']}\n")
    except Exception as e:
        print(f"[WARN] metrics.txt 写入失败: {metrics_path} ({e})")

    print("=" * 72)
    print(f"[DONE] images              : {stats['images']}")
    print(f"       gt instances        : {stats['gt_instances']}")
    print(f"       pred instances      : {stats['pred_instances']}")
    print(f"       tp predictions      : {stats['tp_pred']}")
    print(f"       fp predictions      : {stats['fp_pred']}")
    print(f"       detected gt         : {stats['tp_gt']}")
    print(f"       fn gt               : {stats['fn_gt']}")
    print(f"       precision@{iou_thr:.2f}     : {precision:.6f}")
    print(f"       recall@{iou_thr:.2f}        : {recall:.6f}")
    print(f"       mAP@{iou_thr:.2f}          : {mAP:.6f}")
    print(f"       report_root         : {os.path.abspath(report_root)}")
    print(f"       report_vis_root     : {os.path.abspath(report_vis_root)}")
    print("=" * 72)