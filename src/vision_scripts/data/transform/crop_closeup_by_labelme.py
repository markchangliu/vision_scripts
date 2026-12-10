import json
import os
from typing import Union

from PIL import Image

# 常见图片扩展名（用于在 img_root 下识别图片文件）
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def crop_by_labelme_bbox_img(
    img_p: str,
    labelme_p: str,
    export_dir: str,
    cat_names: Union[list[str], None]
) -> None:
    """根据 labelme json 中的 bbox 抠图。

    每个 bbox 在裁剪前会向上扩展图片高度的 5%（即 y1 -= 0.05 * H）。
    抠出来的图片按 f"{img_stem}_crop{crop_id}{img_ext}" 命名保存到 export_dir。

    Args:
        img_p: 图片路径
        labelme_p: labelme json 标注路径
        export_dir: 抠图输出目录
    """
    os.makedirs(export_dir, exist_ok=True)

    img = Image.open(img_p)
    W, H = img.size

    with open(labelme_p, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_stem, img_ext = os.path.splitext(os.path.basename(img_p))
    pad_y = H * 0.05  # 向上扩展的高度
    pad_x = W * 0.05

    crop_id = 0
    for shape in data.get("shapes", []):
        cat_name = shape["label"]
        if cat_names is not None and cat_name not in cat_names:
            continue

        points = shape.get("points") or []
        if not points:
            continue

        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]

        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        # 向上扩展 5% 图片高度
        y1 -= pad_y

        # 左右各阔展 5%
        x1 -= pad_x
        x2 += pad_x

        # 裁剪到图片范围内
        x1 = max(0, min(int(round(x1)), W))
        x2 = max(0, min(int(round(x2)), W))
        y1 = max(0, min(int(round(y1)), H))
        y2 = max(0, min(int(round(y2)), H))

        if x2 <= x1 or y2 <= y1:
            continue

        crop_img = img.crop((x1, y1, x2, y2))
        out_p = os.path.join(export_dir, f"{img_stem}_crop{crop_id}{img_ext}")
        crop_img.save(out_p)
        crop_id += 1


def crop_by_labelme_bbox_folder(
    img_root: str,
    labelme_root: str,
    export_root: str,
    cat_names: Union[list[str], None]
) -> None:
    """递归处理 img_root 下的所有图片，按同名 labelme json 抠 bbox。

    目录结构约定：
    - img_root 与 labelme_root 的相对路径结构完全一致，只是文件不同：
        img_root/    a/b/c.jpg       -> labelme_root/ a/b/c.json
    - export_root 镜像 img_root 的结构，用来存放抠出来的小图：
        export_root/ a/b/c_crop0.jpg

    对每张图片会调用 crop_by_labelme_bbox_img() 完成实际抠图。
    若某张图片找不到对应的 json，则打印提示并跳过。

    Args:
        img_root: 图片根路径（深度不定）
        labelme_root: labelme json 根路径（与 img_root 结构相同）
        export_root: 抠图输出根路径（与 img_root 结构相同）
    """
    if not os.path.isdir(img_root):
        raise FileNotFoundError(f"img_root not found: {img_root}")
    if not os.path.isdir(labelme_root):
        raise FileNotFoundError(f"labelme_root not found: {labelme_root}")

    os.makedirs(export_root, exist_ok=True)

    total, done, skipped = 0, 0, 0

    for dirpath, _dirnames, filenames in os.walk(img_root):
        for fn in filenames:
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in IMG_EXTS:
                continue

            total += 1
            img_p = os.path.join(dirpath, fn)

            # 计算相对目录，用于在 labelme_root / export_root 中定位
            rel_dir = os.path.relpath(dirpath, img_root)

            labelme_p = os.path.join(labelme_root, rel_dir, stem + ".json")
            if not os.path.isfile(labelme_p):
                print(f"[skip] labelme json not found for: {img_p}  (expected: {labelme_p})")
                skipped += 1
                continue

            export_dir = export_root if rel_dir == "." else os.path.join(export_root, rel_dir)
            os.makedirs(export_dir, exist_ok=True)

            try:
                crop_by_labelme_bbox_img(img_p, labelme_p, export_dir, cat_names)
                done += 1
            except Exception as e:
                print(f"[error] failed on {img_p}: {e}")
                skipped += 1

    print(f"[done] total={total}, processed={done}, skipped={skipped}, export_root={export_root}")