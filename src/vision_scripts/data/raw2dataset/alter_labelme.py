import json
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def alter_labelme_cat(
    img_root: str,
    labelme_root: str,
    old_new_cat_mapping: dict[str, str],
    export_img_root: str,
    export_labelme_root: str,
) -> None:
    img_root_p = Path(img_root)
    labelme_root_p = Path(labelme_root)
    export_img_root_p = Path(export_img_root)
    export_labelme_root_p = Path(export_labelme_root)

    img_paths = sorted(
        p for p in img_root_p.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    for img_path in img_paths:
        rel = img_path.relative_to(img_root_p)

        json_path = labelme_root_p / rel.with_suffix(".json")
        if not json_path.is_file():
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        new_shapes = []
        for s in data.get("shapes", []):
            label = s.get("label")
            if label in old_new_cat_mapping:
                new_shape = dict(s)
                new_shape["label"] = old_new_cat_mapping[label]
                new_shapes.append(new_shape)
            # 否则跳过该 shape

        # 如果所有 shape 都因不在映射中而被过滤掉，则跳过该图
        if not new_shapes:
            continue

        data["shapes"] = new_shapes

        dst_img = export_img_root_p / rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_img)

        dst_json = export_labelme_root_p / rel.with_suffix(".json")
        dst_json.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)