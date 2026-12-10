from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Optional


def _is_relative_to(child: Path, parent: Path) -> bool:
    """
    判断 child 是否在 parent 目录下。
    兼容 Python 3.8，不依赖 Path.is_relative_to。
    """
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _read_first_nonempty_line(path: Path) -> str:
    """
    读取 txt 文件第一行非空内容。
    这里假定 txt 文件中记录的是图片相对于 raw_img_root 的路径。
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                return line

    raise ValueError(f"TXT file is empty: {path}")


def _remove_existing_file(path: Path) -> None:
    """
    删除已存在的普通文件或 symbolic link。
    如果是真实目录，则拒绝删除，避免误删。
    """
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        if path.is_dir():
            raise IsADirectoryError(f"Refuse to remove real directory: {path}")
        path.unlink()


def _replace_file(src: Path, dst: Path) -> None:
    """
    用 src 覆盖 dst。
    如果 dst 已存在，先删除再复制。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    _remove_existing_file(dst)
    shutil.copy2(src, dst)


def _replace_symlink(link_path: Path, target_path: Path, prefer_relative: bool = True) -> None:
    """
    创建或替换 symbolic link。

    参数：
        link_path: 要创建的 symbolic link 路径
        target_path: symbolic link 指向的真实目标路径
        prefer_relative: 是否优先创建相对路径 symbolic link
    """
    link_path.parent.mkdir(parents=True, exist_ok=True)
    _remove_existing_file(link_path)

    if prefer_relative:
        try:
            target = Path(os.path.relpath(target_path, link_path.parent))
        except ValueError:
            # 例如 Windows 下跨盘符时，relpath 可能失败。
            # 此时退化为绝对路径 symbolic link。
            target = target_path
    else:
        target = target_path

    link_path.symlink_to(target)


def _find_labelme_json_for_txt(txt_path: Path) -> Optional[Path]:
    """
    查找和 txt 同名的 labelme json。

    优先精确匹配：
        00000000.txt -> 00000000.json

    如果不存在，再做大小写兜底：
        00000000.JSON
        00000000.Json
    """
    exact_json = txt_path.with_suffix(".json")
    if exact_json.is_file():
        return exact_json

    for candidate in txt_path.parent.glob(f"{txt_path.stem}.*"):
        if candidate.is_file() and candidate.suffix.lower() == ".json":
            return candidate

    return None


def _write_labelme_json_with_symbolic_image(
    json_src: Path,
    json_dst: Path,
    image_link_name: str,
) -> None:
    """
    复制 labelme json，并将 imagePath 改为 symbolic link 图片文件名。

    同时，如果原始 JSON 中有 imageData，则将其置为 None，
    避免 JSON 内嵌 base64 图片数据导致文件过大。
    """
    json_dst.parent.mkdir(parents=True, exist_ok=True)
    _remove_existing_file(json_dst)

    try:
        payload = json.loads(json_src.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        warnings.warn(
            f"Failed to parse labelme JSON, copy as-is. "
            f"src={json_src}, dst={json_dst}, error={exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        shutil.copy2(json_src, json_dst)
        return
    except OSError as exc:
        warnings.warn(
            f"Failed to read labelme JSON, copy as-is. "
            f"src={json_src}, dst={json_dst}, error={exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        shutil.copy2(json_src, json_dst)
        return

    if not isinstance(payload, dict):
        warnings.warn(
            f"Labelme JSON is not a dict, copy as-is. "
            f"src={json_src}, dst={json_dst}",
            RuntimeWarning,
            stacklevel=2,
        )
        shutil.copy2(json_src, json_dst)
        return

    # 让 JSON 指向同目录下的 symbolic link 图片。
    payload["imagePath"] = image_link_name

    # 如果原始 JSON 内嵌了图片 base64 数据，清空它。
    # labelme 通常会根据 imagePath 重新读取图片。
    if "imageData" in payload:
        payload["imageData"] = None

    json_dst.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_mirror_dataset_labelme(
    labelme_dataset_root: str,
    raw_img_root: str,
    export_root: str,
) -> None:
    """
    根据上一步打包好的 labelme dataset 中的 txt 图片链接文件，
    创建一个新的可视化数据集目录。

    新目录 export_root 的结构与 labelme_dataset_root 相同，
    但会额外增加图片 symbolic link。

    输入约定：
        labelme_dataset_root/
            train/
                00000000.txt
                00000000.json   # 可选
                00000001.txt
            test/
                00000002.txt
                00000002.json   # 可选

        txt 文件内容示例：
            20260101_hkclr_train/part1/A.png

        raw_img_root/
            20260101_hkclr_train/
                part1/
                    A.png

    输出示例：
        export_root/
            train/
                00000000.txt
                00000000.json
                00000000.png -> raw_img_root/20260101_hkclr_train/part1/A.png
                00000001.txt
                00000001.jpeg -> raw_img_root/.../B.jpeg
            test/
                00000002.txt
                00000002.json
                00000002.jpg -> raw_img_root/.../C.jpg

    行为说明：
    - 遍历 labelme_dataset_root 下所有 .txt 文件；
    - 在 export_root 中保持相同相对路径结构；
    - 复制 .txt 文件；
    - 如果存在同名 .json，则复制并改写：
          imagePath = <symbolic link 图片文件名>
          imageData = null
    - 根据 txt 中的相对路径，在 raw_img_root 下找到原始图片；
    - 创建 symbolic link 图片：
          文件名 = txt 的 stem + 原始图片后缀
      例如：
          00000000.txt + A.png -> 00000000.png
    - symbolic link 默认尽量使用相对路径，便于整体迁移；
      如果相对路径不可用，例如 Windows 跨盘符，则退化为绝对路径。
    - 本函数不会清空 export_root，只会覆盖同名文件 / symbolic link。
    """
    label_root = Path(labelme_dataset_root).expanduser().resolve()
    img_root = Path(raw_img_root).expanduser().resolve()
    out_root = Path(export_root).expanduser().resolve()

    if not label_root.is_dir():
        raise FileNotFoundError(
            f"labelme_dataset_root does not exist or is not a directory: {label_root}"
        )

    if not img_root.is_dir():
        raise FileNotFoundError(
            f"raw_img_root does not exist or is not a directory: {img_root}"
        )

    if out_root.exists() and not out_root.is_dir():
        raise NotADirectoryError(
            f"export_root exists but is not a directory: {out_root}"
        )

    # 避免把导出目录建在 labelme_dataset_root 内部，否则可能自我复制。
    if out_root == label_root or _is_relative_to(out_root, label_root):
        raise ValueError(
            "export_root must not be the same as, or inside, labelme_dataset_root."
        )

    # 避免导出目录和原始图片根目录完全相同。
    if out_root == img_root:
        raise ValueError(
            "export_root must not be the same as raw_img_root."
        )

    out_root.mkdir(parents=True, exist_ok=True)

    # 收集所有 txt。
    # 虽然你的 labelme_dataset_root 内部通常是 train/test 平铺，
    # 但这里用 rglob 更稳健，也能兼容未来可能出现的子目录结构。
    txt_paths = sorted(
        label_root.rglob("*.txt"),
        key=lambda p: p.relative_to(label_root).as_posix(),
    )

    if not txt_paths:
        warnings.warn(
            f"No .txt files found under labelme_dataset_root: {label_root}",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    for txt_src in txt_paths:
        # 保持 labelme_dataset_root 中的相对路径结构。
        # 例如：
        #   labelme_dataset_root/train/00000000.txt
        # 对应：
        #   export_root/train/00000000.txt
        rel_txt_path = txt_src.relative_to(label_root)
        txt_dst = out_root / rel_txt_path

        # 先复制 txt 链接文件。
        _replace_file(txt_src, txt_dst)

        # 读取 txt 中记录的相对图片路径。
        rel_img_path_str = _read_first_nonempty_line(txt_src)
        rel_img_path = Path(rel_img_path_str)

        # 拼接得到原始图片路径。
        # 按你的要求，txt 中记录的是相对于 raw_img_root 的路径。
        if rel_img_path.is_absolute():
            img_src = rel_img_path.resolve()
        else:
            img_src = (img_root / rel_img_path).resolve()

        # 安全检查：避免 txt 中通过 ../ 跳出 raw_img_root。
        if not _is_relative_to(img_src, img_root):
            raise ValueError(
                f"TXT points to an image outside raw_img_root. "
                f"txt={txt_src}, raw_img_root={img_root}, resolved_image={img_src}"
            )

        # 如果原始图片不存在，直接报错。
        # 如果你希望跳过缺失图片而不是中断，可以把下面的 raise 改成：
        #   warnings.warn(..., RuntimeWarning, stacklevel=2)
        #   continue
        if not img_src.is_file():
            raise FileNotFoundError(
                f"Raw image not found. "
                f"txt={txt_src}, expected_image={img_src}"
            )

        # 创建 symbolic link 图片。
        # 命名规则：
        #   txt 的 stem + 原始图片后缀
        # 例如：
        #   00000000.txt + A.png -> 00000000.png
        #   00000001.txt + B.jpeg -> 00000001.jpeg
        img_dst = txt_dst.with_suffix(img_src.suffix)
        _replace_symlink(
            link_path=img_dst,
            target_path=img_src,
            prefer_relative=True,
        )

        # 处理同名 labelme json。
        json_src = _find_labelme_json_for_txt(txt_src)
        if json_src is None:
            # 没有标注文件也正常，只保留 txt 和 symbolic link 图片。
            continue

        json_dst = txt_dst.with_suffix(".json")

        # 复制 JSON，并把 imagePath 改成 symbolic link 图片文件名。
        # 这样 labelme 打开 export_root/train 或 export_root/test 时，
        # 可以直接通过同目录下的 symbolic link 图片进行可视化。
        _write_labelme_json_with_symbolic_image(
            json_src=json_src,
            json_dst=json_dst,
            image_link_name=img_dst.name,
        )