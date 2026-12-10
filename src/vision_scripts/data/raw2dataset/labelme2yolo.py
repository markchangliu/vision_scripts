from __future__ import annotations

import json
import math
import shutil
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Literal


YOLO_SPLITS = ("train", "test")


def _reset_dir(path: Path) -> None:
    """
    清空并重建目录。
    """
    if path.exists():
        if not path.is_dir():
            raise NotADirectoryError(f"Expected a directory, but got: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _iter_files_by_suffix(root: Path, suffix: str) -> List[Path]:
    """
    遍历 root 下指定后缀的文件，并排序。
    后缀比较不区分大小写。
    """
    suffix = suffix.lower()
    return sorted(
        (
            p
            for p in root.iterdir()
            if p.is_file() and p.suffix.lower() == suffix
        ),
        key=lambda p: p.name,
    )


def _clip01(value: float) -> float:
    """
    将数值裁剪到 [0, 1]。
    """
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _format_coord(value: float) -> str:
    """
    格式化 YOLO 坐标。
    避免出现 -0.000000 这种看起来怪怪的值。
    """
    if abs(value) < 5e-7:
        value = 0.0
    elif abs(value - 1.0) < 5e-7:
        value = 1.0
    return f"{value:.6f}"


def _dedupe_polygon_points(flat_points: Sequence[float]) -> List[float]:
    """
    对扁平化的 polygon 点序列去重。

    输入格式：
        [x1, y1, x2, y2, x3, y3, ...]

    输出格式：
        [x1, y1, x2, y2, x3, y3, ...]

    处理两类常见问题：
    1. 连续重复点；
    2. 首尾闭合重复点。
    """
    out: List[float] = []
    last_x: float | None = None
    last_y: float | None = None

    for i in range(0, len(flat_points), 2):
        x = flat_points[i]
        y = flat_points[i + 1]

        # 轻微数值噪声清理
        if abs(x) < 1e-12:
            x = 0.0
        if abs(y) < 1e-12:
            y = 0.0
        if abs(x - 1.0) < 1e-12:
            x = 1.0
        if abs(y - 1.0) < 1e-12:
            y = 1.0

        if last_x is None or last_y is None:
            out.extend((x, y))
            last_x, last_y = x, y
            continue

        if abs(x - last_x) > 1e-12 or abs(y - last_y) > 1e-12:
            out.extend((x, y))
            last_x, last_y = x, y

    # 如果首尾点重复，去掉最后一个点
    if len(out) >= 6:
        first_x, first_y = out[0], out[1]
        last_x, last_y = out[-2], out[-1]
        if abs(first_x - last_x) <= 1e-12 and abs(first_y - last_y) <= 1e-12:
            out = out[:-2]

    return out


def _extract_image_size(payload: Dict) -> Tuple[int, int] | None:
    """
    从 labelme JSON 中提取图片宽高。

    常见字段：
        imageWidth
        imageHeight

    也兼容一些变体：
        image_width
        image_height
    """
    width = payload.get("imageWidth", payload.get("image_width"))
    height = payload.get("imageHeight", payload.get("image_height"))

    if width is None or height is None:
        return None

    try:
        width_i = int(width)
        height_i = int(height)
    except (TypeError, ValueError):
        return None

    if width_i <= 0 or height_i <= 0:
        return None

    return width_i, height_i

def convert_labelme_json_to_yolo_txt_bbox(
    labelme_json_path: str | Path,
    yolo_txt_path: str | Path,
    cat_name_id_dict: Dict[str, int],
    *,
    strict_image_size: bool = True,
) -> int:
    """
    将单个 labelme bbox(rectangle) JSON 转换为单个 YOLO detection TXT。

    参数：
        labelme_json_path:
            输入 labelme JSON 路径。

        yolo_txt_path:
            输出 YOLO TXT 路径。

        cat_name_id_dict:
            类别名称到 YOLO class id 的映射。
            例如：
                {
                    "pill": 0,
                    "box": 1,
                }

        strict_image_size:
            如果为 True，当 JSON 中缺少 imageWidth/imageHeight 时抛异常。
            如果为 False，则写出空 TXT，并发出 warning。

    返回：
        成功写入 YOLO TXT 的有效 bbox 数量。

    转换规则：
        - 只处理 shape_type == "rectangle" 的标注；
        - 非 rectangle 标注会被忽略；
        - 未知类别会被忽略并发出 warning；
        - 每个 rectangle 必须恰好包含 2 个点（左上、右下，或任意对角两点）；
        - 两个点的 x/y 会分别取 min/max 以规范化顺序；
        - bbox 会先按 imageWidth/imageHeight 裁剪到图像范围，再计算中心点与宽高；
        - 输出格式：`class_id cx cy w h`，全部归一化到 [0, 1]；
        - 裁剪后宽或高 <= 0 的 bbox 会被跳过；
        - 如果一个 JSON 中没有有效 bbox，会生成空 TXT。
    """
    json_path = Path(labelme_json_path).expanduser().resolve()
    out_path = Path(yolo_txt_path).expanduser().resolve()

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        raw_text = json_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to read labelme JSON: {json_path}") from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid labelme JSON: {json_path}") from exc

    if not isinstance(payload, dict):
        raise TypeError(f"Labelme JSON root is not an object: {json_path}")

    image_size = _extract_image_size(payload)
    if image_size is None:
        msg = f"Missing or invalid imageWidth/imageHeight in labelme JSON: {json_path}"
        if strict_image_size:
            raise ValueError(msg)

        warnings.warn(
            msg + "; writing empty YOLO label file.",
            RuntimeWarning,
            stacklevel=2,
        )
        out_path.write_text("", encoding="utf-8")
        return 0

    img_w, img_h = image_size

    shapes = payload.get("shapes", [])
    if not isinstance(shapes, list):
        warnings.warn(
            f"'shapes' field is not a list in {json_path}; treated as empty.",
            RuntimeWarning,
            stacklevel=2,
        )
        shapes = []

    yolo_lines: List[str] = []

    for shape_idx, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            warnings.warn(
                f"Shape #{shape_idx} in {json_path} is not an object; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        shape_type = shape.get("shape_type")
        if not isinstance(shape_type, str) or shape_type.lower() != "rectangle":
            # 只转换 rectangle(bbox)，其他类型忽略。
            continue

        label = shape.get("label")
        if label not in cat_name_id_dict:
            warnings.warn(
                f"Unknown label {label!r} in {json_path}, shape #{shape_idx}; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        try:
            class_id = int(cat_name_id_dict[label])
        except (TypeError, ValueError):
            warnings.warn(
                f"Invalid class id for label {label!r} in {json_path}; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        points = shape.get("points")
        if not isinstance(points, list) or len(points) != 2:
            warnings.warn(
                f"Rectangle shape #{shape_idx} in {json_path} must contain exactly 2 points; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        coords: List[float] = []
        valid = True

        for point_idx, point in enumerate(points):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                warnings.warn(
                    f"Invalid point #{point_idx} in rectangle shape #{shape_idx} "
                    f"of {json_path}; skipped this shape.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                valid = False
                break

            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError):
                warnings.warn(
                    f"Non-numeric point #{point_idx} in rectangle shape #{shape_idx} "
                    f"of {json_path}; skipped this shape.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                valid = False
                break

            if not (math.isfinite(x) and math.isfinite(y)):
                warnings.warn(
                    f"Non-finite point #{point_idx} in rectangle shape #{shape_idx} "
                    f"of {json_path}; skipped this shape.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                valid = False
                break

            coords.append(x)
            coords.append(y)

        if not valid:
            continue

        x1_raw, y1_raw, x2_raw, y2_raw = coords

        # 先按图像边界裁剪到 [0, img_w] x [0, img_h]
        x_min_px = max(0.0, min(x1_raw, x2_raw))
        x_max_px = min(float(img_w), max(x1_raw, x2_raw))
        y_min_px = max(0.0, min(y1_raw, y2_raw))
        y_max_px = min(float(img_h), max(y1_raw, y2_raw))

        w_px = x_max_px - x_min_px
        h_px = y_max_px - y_min_px

        if w_px <= 0.0 or h_px <= 0.0:
            warnings.warn(
                f"Rectangle shape #{shape_idx} in {json_path} has non-positive "
                f"width/height after clipping; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        cx_px = (x_min_px + x_max_px) / 2.0
        cy_px = (y_min_px + y_max_px) / 2.0

        nx = _clip01(cx_px / float(img_w))
        ny = _clip01(cy_px / float(img_h))
        nw = _clip01(w_px / float(img_w))
        nh = _clip01(h_px / float(img_h))

        yolo_lines.append(
            f"{class_id} "
            f"{_format_coord(nx)} "
            f"{_format_coord(ny)} "
            f"{_format_coord(nw)} "
            f"{_format_coord(nh)}"
        )

    if yolo_lines:
        out_text = "\n".join(yolo_lines) + "\n"
    else:
        out_text = ""

    out_path.write_text(out_text, encoding="utf-8")

    return len(yolo_lines)


def convert_labelme_json_to_yolo_txt_poly(
    labelme_json_path: str | Path,
    yolo_txt_path: str | Path,
    cat_name_id_dict: Dict[str, int],
    *,
    strict_image_size: bool = True,
) -> int:
    """
    将单个 labelme polygon JSON 转换为单个 YOLO segmentation TXT。

    参数：
        labelme_json_path:
            输入 labelme JSON 路径。

        yolo_txt_path:
            输出 YOLO TXT 路径。

        cat_name_id_dict:
            类别名称到 YOLO class id 的映射。
            例如：
                {
                    "pill": 0,
                    "box": 1,
                }

        strict_image_size:
            如果为 True，当 JSON 中缺少 imageWidth/imageHeight 时抛异常。
            如果为 False，则写出空 TXT，并发出 warning。

    返回：
        成功写入 YOLO TXT 的有效 polygon 数量。

    转换规则：
        - 只处理 shape_type == "polygon" 的标注；
        - 非 polygon 标注会被忽略；
        - 未知类别会被忽略并发出 warning；
        - 多边形点会按 imageWidth/imageHeight 归一化；
        - 归一化后的坐标会被裁剪到 [0, 1]；
        - 如果一个 JSON 中没有有效 polygon，会生成空 TXT。
    """
    json_path = Path(labelme_json_path).expanduser().resolve()
    out_path = Path(yolo_txt_path).expanduser().resolve()

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        raw_text = json_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to read labelme JSON: {json_path}") from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid labelme JSON: {json_path}") from exc

    if not isinstance(payload, dict):
        raise TypeError(f"Labelme JSON root is not an object: {json_path}")

    image_size = _extract_image_size(payload)
    if image_size is None:
        msg = f"Missing or invalid imageWidth/imageHeight in labelme JSON: {json_path}"
        if strict_image_size:
            raise ValueError(msg)

        warnings.warn(
            msg + "; writing empty YOLO label file.",
            RuntimeWarning,
            stacklevel=2,
        )
        out_path.write_text("", encoding="utf-8")
        return 0

    img_w, img_h = image_size

    shapes = payload.get("shapes", [])
    if not isinstance(shapes, list):
        warnings.warn(
            f"'shapes' field is not a list in {json_path}; treated as empty.",
            RuntimeWarning,
            stacklevel=2,
        )
        shapes = []

    yolo_lines: List[str] = []

    for shape_idx, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            warnings.warn(
                f"Shape #{shape_idx} in {json_path} is not an object; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        shape_type = shape.get("shape_type")
        if not isinstance(shape_type, str) or shape_type.lower() != "polygon":
            # 只转换 polygon，其他类型忽略。
            continue

        label = shape.get("label")
        if label not in cat_name_id_dict:
            warnings.warn(
                f"Unknown label {label!r} in {json_path}, shape #{shape_idx}; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        try:
            class_id = int(cat_name_id_dict[label])
        except (TypeError, ValueError):
            warnings.warn(
                f"Invalid class id for label {label!r} in {json_path}; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        points = shape.get("points")
        if not isinstance(points, list) or len(points) < 3:
            warnings.warn(
                f"Polygon shape #{shape_idx} in {json_path} has invalid or too few points; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        flat_points: List[float] = []
        valid = True

        for point_idx, point in enumerate(points):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                warnings.warn(
                    f"Invalid point #{point_idx} in polygon shape #{shape_idx} "
                    f"of {json_path}; skipped this shape.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                valid = False
                break

            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError):
                warnings.warn(
                    f"Non-numeric point #{point_idx} in polygon shape #{shape_idx} "
                    f"of {json_path}; skipped this shape.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                valid = False
                break

            if not (math.isfinite(x) and math.isfinite(y)):
                warnings.warn(
                    f"Non-finite point #{point_idx} in polygon shape #{shape_idx} "
                    f"of {json_path}; skipped this shape.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                valid = False
                break

            nx = _clip01(x / float(img_w))
            ny = _clip01(y / float(img_h))

            flat_points.extend((nx, ny))

        if not valid:
            continue

        flat_points = _dedupe_polygon_points(flat_points)

        # 去重之后仍然至少要 3 个点，即 6 个坐标值
        if len(flat_points) < 6:
            warnings.warn(
                f"Polygon shape #{shape_idx} in {json_path} has fewer than 3 unique points "
                f"after normalization; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        coord_text = " ".join(_format_coord(v) for v in flat_points)
        yolo_lines.append(f"{class_id} {coord_text}")

    if yolo_lines:
        out_text = "\n".join(yolo_lines) + "\n"
    else:
        out_text = ""

    out_path.write_text(out_text, encoding="utf-8")

    return len(yolo_lines)


def dataset_labelme2yolo(
    labelme_dataset_root: str,
    export_yolo_root: str,
    cat_name_id_dict: Dict[str, int],
    shape_type: Literal["poly", "bbox"]
) -> None:
    """
    将 pack_raw_to_labelme_dataset 生成的 labelme dataset 转换为 YOLO segmentation dataset。

    输入结构示例：
        labelme_dataset_root/
            train/
                00000000.txt
                00000000.json
                00000001.txt
            test/
                00000002.txt
                00000002.json

    其中：
        00000000.txt 内容是图片相对于 raw_img_root 的路径。
        00000000.json 是 labelme polygon 标注。

    输出结构示例：
        export_yolo_root/
            symbolics/
                train/
                    00000000.txt
                    00000001.txt
                test/
                    00000002.txt
            labels/
                train/
                    00000000.txt
                    00000001.txt
                test/
                    00000002.txt

    行为说明：
        - 只处理 labelme_dataset_root 下的 train/test 两个 split；
        - 将 labelme_dataset_root/{split}/*.txt 复制到：
              export_yolo_root/{split}/symbolics/*.txt
        - 将 labelme_dataset_root/{split}/*.json 转换为 YOLO TXT：
              export_yolo_root/{split}/labels/*.txt
        - 转换时只处理 labelme polygon；
        - 未知类别会被跳过并发出 warning；
        - 没有有效 polygon 的 JSON 会生成空 YOLO TXT；
        - 本函数会清空：
              export_yolo_root/symbolics/train
              export_yolo_root/symbolics/test
              export_yolo_root/labels/train
              export_yolo_root/labels/test
    """
    label_root = Path(labelme_dataset_root).expanduser().resolve()
    out_root = Path(export_yolo_root).expanduser().resolve()

    if not label_root.is_dir():
        raise FileNotFoundError(
            f"labelme_dataset_root does not exist or is not a directory: {label_root}"
        )

    if out_root.exists() and not out_root.is_dir():
        raise NotADirectoryError(
            f"export_yolo_root exists but is not a directory: {out_root}"
        )

    if out_root == label_root:
        raise ValueError(
            "export_yolo_root must not be the same as labelme_dataset_root."
        )

    # 标准化类别映射
    mapping: Dict[str, int] = {}
    for name, class_id in cat_name_id_dict.items():
        try:
            mapping[str(name)] = int(class_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid cat_name_id_dict item: {name!r}: {class_id!r}"
            ) from exc

    # 创建并清空目标目录
    for split in YOLO_SPLITS:
        _reset_dir(out_root / "symbolics" / split)
        _reset_dir(out_root / "labels" / split)

    for split in YOLO_SPLITS:
        src_split_dir = label_root / split

        if not src_split_dir.is_dir():
            warnings.warn(
                f"Split directory not found, skipped: {src_split_dir}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        dst_symbolics_dir = out_root / "symbolics" / split
        dst_labels_dir = out_root / "labels" / split

        # 1. 复制 txt 图片链接文件
        txt_files = _iter_files_by_suffix(src_split_dir, ".txt")
        for txt_src in txt_files:
            txt_dst = dst_symbolics_dir / txt_src.name
            shutil.copy2(txt_src, txt_dst)

        # 2. 转换 labelme json 到 yolo txt
        json_files = _iter_files_by_suffix(src_split_dir, ".json")
        for json_src in json_files:
            # 可选检查：json 是否存在同名 txt 链接文件
            expected_txt = src_split_dir / f"{json_src.stem}.txt"
            if not expected_txt.is_file():
                warnings.warn(
                    f"Labelme JSON has no matching txt link file: {json_src}",
                    RuntimeWarning,
                    stacklevel=2,
                )

            yolo_txt_dst = dst_labels_dir / f"{json_src.stem}.txt"

            if shape_type == "poly":
                convert_labelme_json_to_yolo_txt_poly(
                    labelme_json_path=json_src,
                    yolo_txt_path=yolo_txt_dst,
                    cat_name_id_dict=mapping,
                    strict_image_size=True,
                )
            elif shape_type == "bbox":
                convert_labelme_json_to_yolo_txt_bbox(
                    labelme_json_path=json_src,
                    yolo_txt_path=yolo_txt_dst,
                    cat_name_id_dict=mapping,
                    strict_image_size=True,
                )
            else:
                raise NotImplementedError