import json
import shutil
from pathlib import Path
from typing import Union

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def filter_labelme_by_cats(
    img_root: str,
    labelme_root: str,
    include_cats: list[str],
    export_img_root: Union[str, None],
    export_labelme_root: str,
) -> None:
    """按类别过滤 labelme 标注，并同步导出图片与过滤后的 json。

    规则：
      1. 遍历 img_root 下所有图片（保持相对路径结构）。
      2. 在 labelme_root 中找同名 .json；若不存在则跳过该图片。
      3. 删除 shapes 中 label 不在 include_cats 的项。
      4. 如果过滤后 shapes 为空（该图不含任何目标类别），跳过该图片。
      5. 将图片与过滤后的 json 按相同相对路径导出到目标目录。
    """
    img_root_p = Path(img_root)
    labelme_root_p = Path(labelme_root)
    export_labelme_root_p = Path(export_labelme_root)

    if export_img_root is not None:
        export_img_root_p = Path(export_img_root)

    include_set = set(include_cats)

    # 收集所有图片文件
    img_paths = sorted(
        p for p in img_root_p.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    for img_path in img_paths:
        rel = img_path.relative_to(img_root_p)

        # 找到对应的 labelme json
        json_path = labelme_root_p / rel.with_suffix(".json")
        if not json_path.is_file():
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        original_shapes = data.get("shapes", [])
        filtered_shapes = [
            s for s in original_shapes if s.get("label") in include_set
        ]

        # 该图不含任何目标类别标注，则跳过
        if not filtered_shapes:
            continue

        data["shapes"] = filtered_shapes

        # 导出图片
        if export_img_root is not None:
            dst_img = export_img_root_p / rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, dst_img)

        # 导出 json
        dst_json = export_labelme_root_p / rel.with_suffix(".json")
        dst_json.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)