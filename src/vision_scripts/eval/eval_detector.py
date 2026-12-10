from __future__ import annotations

import json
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


@dataclass(frozen=True)
class ShapeBox:
    label: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    shape: dict


# ----------------------------------------------------------------------
# 基础 IO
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
    """清空并重建目录，保证 report 目录里只有本次结果。"""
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


# ----------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------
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
    """
    只画 bbox，不画 label。

    Args:
        img: BGR 图片
        bboxes: (N, 4), x1y1x2y2
        color: BGR 颜色
    """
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


def _visualize_bbox_groups(
    img: np.ndarray,
    groups: list[tuple[NDArray[np.integer], tuple[int, int, int]]],
) -> np.ndarray:
    """
    按顺序画多组 bbox。

    groups:
        [(bboxes_1, color_1), (bboxes_2, color_2), ...]

    后面的 group 会画在前面的 group 上层。
    """
    vis = img.copy()

    for bboxes, color in groups:
        if bboxes is None or len(bboxes) == 0:
            continue
        vis = visualize_bboxes_on_image(vis, bboxes, color)

    return vis


def _to_int_bboxes(items: list[ShapeBox]) -> NDArray[np.int32]:
    if not items:
        return np.zeros((0, 4), dtype=np.int32)

    boxes = np.array([item.bbox for item in items], dtype=np.float64)
    return np.rint(boxes).astype(np.int32)


# ----------------------------------------------------------------------
# 文件收集
# ----------------------------------------------------------------------
def _collect_image_files(root: str) -> dict[str, tuple[str, str]]:
    """
    返回:
        rel_stem -> (abs_image_path, rel_image_path)
    """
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
    """
    返回:
        rel_stem -> abs_json_path
    """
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


def _extract_shape_boxes(data: Optional[dict]) -> list[ShapeBox]:
    """
    从 labelme json 中提取 bbox。
    rectangle / polygon / linestrip 都统一转成外接矩形。
    point / circle 不参与 bbox detection 评估。
    """
    items: list[ShapeBox] = []

    if not isinstance(data, dict):
        return items

    shapes = data.get("shapes", []) or []

    for shape in shapes:
        if not isinstance(shape, dict):
            continue

        label = str(shape.get("label", "")).strip()

        shape_type = str(shape.get("shape_type", "")).lower()
        if shape_type in {"point", "circle"}:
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

        if not np.isfinite(arr).all():
            continue

        x1 = float(arr[:, 0].min())
        y1 = float(arr[:, 1].min())
        x2 = float(arr[:, 0].max())
        y2 = float(arr[:, 1].max())

        if x2 <= x1 or y2 <= y1:
            continue

        items.append(
            ShapeBox(
                label=label,
                bbox=(x1, y1, x2, y2),
                shape=shape,
            )
        )

    return items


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
# IoU 与匹配
# ----------------------------------------------------------------------
def _boxes_from_items(items: list[ShapeBox]) -> NDArray[np.float64]:
    if not items:
        return np.zeros((0, 4), dtype=np.float64)
    return np.array([item.bbox for item in items], dtype=np.float64)


def _iou_matrix(
    gt_boxes: NDArray[np.float64],
    pred_boxes: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    返回 shape = (num_gt, num_pred) 的 IoU 矩阵。
    """
    m = gt_boxes.shape[0]
    n = pred_boxes.shape[0]

    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.float64)

    x1 = np.maximum(gt_boxes[:, None, 0], pred_boxes[None, :, 0])
    y1 = np.maximum(gt_boxes[:, None, 1], pred_boxes[None, :, 1])
    x2 = np.minimum(gt_boxes[:, None, 2], pred_boxes[None, :, 2])
    y2 = np.minimum(gt_boxes[:, None, 3], pred_boxes[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    area_gt = (
        np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) *
        np.maximum(0.0, gt_boxes[:, 3] - gt_boxes[:, 1])
    )
    area_pred = (
        np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) *
        np.maximum(0.0, pred_boxes[:, 3] - pred_boxes[:, 1])
    )

    union = area_gt[:, None] + area_pred[None, :] - inter

    iou = np.zeros_like(inter, dtype=np.float64)
    valid = union > IOU_EPS
    iou[valid] = inter[valid] / union[valid]

    return iou


def _match_items(
    gt_items: list[ShapeBox],
    pred_items: list[ShapeBox],
    iou_thr: float,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """
    class-agnostic bbox 匹配：

    - 一个 gt 可以被多个 pred 命中；
    - 一个 pred 只要命中任意 gt，就算 TP prediction；
    - 一个 gt 只要被任意 pred 命中，就算 detected gt，否则 FN。

    返回:
        gt_matched, pred_matched, match_matrix
    """
    gt_boxes = _boxes_from_items(gt_items)
    pred_boxes = _boxes_from_items(pred_items)

    iou_mat = _iou_matrix(gt_boxes, pred_boxes)
    match_mat = iou_mat >= (iou_thr - IOU_EPS)

    gt_matched = match_mat.any(axis=1)
    pred_matched = match_mat.any(axis=0)

    return gt_matched, pred_matched, match_mat


# ----------------------------------------------------------------------
# 导出 report labelme json
# ----------------------------------------------------------------------
def _write_report_labelme(
    out_json_path: str,
    image_filename: str,
    img_w: Optional[int],
    img_h: Optional[int],
    items: list[ShapeBox],
) -> bool:
    shapes = []

    for item in items:
        shape = dict(item.shape)
        x1, y1, x2, y2 = item.bbox

        shape.update({
            "label": item.label,
            "points": [
                [float(x1), float(y1)],
                [float(x2), float(y2)],
            ],
            "shape_type": "rectangle",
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
def eval_detect(
    img_root: str,
    gt_labelme_root: str,
    pred_labelme_root: str,
    iou: float,
    report_root: str,
    vis_fp_color: tuple[int, int, int],
    vis_fn_color: tuple[int, int, int],
    vis_tp_color: tuple[int, int, int],
) -> None:
    """
    评估 bbox detection 结果，并导出 TP / FP / FN 的 labelme json、彩色可视化图片和指标文件。

    可视化颜色规则:
        - vis_gt:
            - 被命中的 GT bbox: vis_tp_color
            - 漏检 FN GT bbox: vis_fn_color
        - vis_pred:
            - 命中 GT 的 Pred bbox: vis_tp_color
            - 误检 FP Pred bbox: vis_fp_color
        - vis_gt_vs_pred:
            - 左图与 vis_gt 相同
            - 右图与 vis_pred 相同
        - vis_tp:
            - 只画 TP prediction，颜色 vis_tp_color
        - vis_fp:
            - 只画 FP prediction，颜色 vis_fp_color
        - vis_fn:
            - 只画 FN ground truth，颜色 vis_fn_color
    """
    iou_thr = float(iou)
    if not (0.0 <= iou_thr <= 1.0):
        raise ValueError(f"iou 必须在 [0, 1] 之间，当前为: {iou}")

    if not report_root:
        raise ValueError("report_root 不能为空")

    fp_color = _normalize_bgr_color(vis_fp_color, "vis_fp_color")
    fn_color = _normalize_bgr_color(vis_fn_color, "vis_fn_color")
    tp_color = _normalize_bgr_color(vis_tp_color, "vis_tp_color")

    os.makedirs(report_root, exist_ok=True)

    # 你问题中的 report_vis 对应这里的 report_vis_root。
    # 为了兼容上一版目录结构，默认 report_vis_root = report_root。
    # 如果确实想要 report_root/report_vis/vis_*，改成:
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
        "gt_boxes": 0,
        "pred_boxes": 0,
        "matched_pairs": 0,
        "tp_pred": 0,
        "fp_pred": 0,
        "tp_gt": 0,
        "fn_gt": 0,
        "missing_gt_json": 0,
        "missing_pred_json": 0,
        "img_read_fail": 0,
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

            gt_items = _extract_shape_boxes(gt_data)
            pred_items = _extract_shape_boxes(pred_data)

            img = _imread_unicode(img_path)
            if img is None:
                stats["img_read_fail"] += 1
                print(f"[WARN] 图片读取失败，将跳过可视化: {img_path}")

            img_w, img_h = _infer_image_size(img, gt_data, pred_data)

            gt_matched, pred_matched, match_mat = _match_items(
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

            stats["gt_boxes"] += len(gt_items)
            stats["pred_boxes"] += len(pred_items)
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
                if not _write_report_labelme(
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
                if not _write_report_labelme(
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
                if not _write_report_labelme(
                    out_json_path=out_path,
                    image_filename=image_filename,
                    img_w=img_w,
                    img_h=img_h,
                    items=fn_items,
                ):
                    stats["json_write_fail"] += 1

            # ---------------- 可视化 ----------------
            if img is not None:
                tp_pred_bboxes = _to_int_bboxes(tp_items)
                fp_pred_bboxes = _to_int_bboxes(fp_items)
                tp_gt_bboxes = _to_int_bboxes(gt_tp_items)
                fn_gt_bboxes = _to_int_bboxes(fn_items)

                # vis_gt:
                # 先画 FN，再画 GT-TP，重叠时 TP 更醒目
                vis_gt_img = _visualize_bbox_groups(
                    img=img,
                    groups=[
                        (fn_gt_bboxes, fn_color),
                        (tp_gt_bboxes, tp_color),
                    ],
                )

                # vis_pred:
                # 先画 FP，再画 Pred-TP，重叠时 TP 更醒目
                vis_pred_img = _visualize_bbox_groups(
                    img=img,
                    groups=[
                        (fp_pred_bboxes, fp_color),
                        (tp_pred_bboxes, tp_color),
                    ],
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
                    vis_tp_img = _visualize_bbox_groups(
                        img=img,
                        groups=[
                            (tp_pred_bboxes, tp_color),
                        ],
                    )
                    if not _imwrite_unicode(
                        os.path.join(report_dirs["vis_tp"], img_rel),
                        vis_tp_img,
                    ):
                        stats["vis_write_fail"] += 1

                # vis_fp: 只画 FP prediction
                if fp_items:
                    vis_fp_img = _visualize_bbox_groups(
                        img=img,
                        groups=[
                            (fp_pred_bboxes, fp_color),
                        ],
                    )
                    if not _imwrite_unicode(
                        os.path.join(report_dirs["vis_fp"], img_rel),
                        vis_fp_img,
                    ):
                        stats["vis_write_fail"] += 1

                # vis_fn: 只画 FN ground truth
                if fn_items:
                    vis_fn_img = _visualize_bbox_groups(
                        img=img,
                        groups=[
                            (fn_gt_bboxes, fn_color),
                        ],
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
        stats["tp_pred"] / stats["pred_boxes"]
        if stats["pred_boxes"] > 0
        else 0.0
    )

    recall = (
        stats["tp_gt"] / stats["gt_boxes"]
        if stats["gt_boxes"] > 0
        else 0.0
    )

    # 题目要求不考虑 confidence 排序，因此 PR 曲线退化为一个全局点。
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
            f.write(f"num_gt_boxes: {stats['gt_boxes']}\n")
            f.write(f"num_pred_boxes: {stats['pred_boxes']}\n")
            f.write(f"tp_predictions: {stats['tp_pred']}\n")
            f.write(f"fp_predictions: {stats['fp_pred']}\n")
            f.write(f"detected_gt_boxes: {stats['tp_gt']}\n")
            f.write(f"fn_gt_boxes: {stats['fn_gt']}\n")
            f.write(f"matched_pairs: {stats['matched_pairs']}\n")
            f.write(f"missing_gt_json: {stats['missing_gt_json']}\n")
            f.write(f"missing_pred_json: {stats['missing_pred_json']}\n")
            f.write(f"img_read_fail: {stats['img_read_fail']}\n")
            f.write(f"json_write_fail: {stats['json_write_fail']}\n")
            f.write(f"vis_write_fail: {stats['vis_write_fail']}\n")
            f.write(f"fail: {stats['fail']}\n")
    except Exception as e:
        print(f"[WARN] metrics.txt 写入失败: {metrics_path} ({e})")

    print("=" * 72)
    print(f"[DONE] images              : {stats['images']}")
    print(f"       gt boxes            : {stats['gt_boxes']}")
    print(f"       pred boxes          : {stats['pred_boxes']}")
    print(f"       tp predictions      : {stats['tp_pred']}")
    print(f"       fp predictions      : {stats['fp_pred']}")
    print(f"       detected gt boxes   : {stats['tp_gt']}")
    print(f"       fn gt boxes         : {stats['fn_gt']}")
    print(f"       precision@{iou_thr:.2f}     : {precision:.6f}")
    print(f"       recall@{iou_thr:.2f}        : {recall:.6f}")
    print(f"       mAP@{iou_thr:.2f}          : {mAP:.6f}")
    print(f"       report_root         : {os.path.abspath(report_root)}")
    print(f"       report_vis_root     : {os.path.abspath(report_vis_root)}")
    print("=" * 72)