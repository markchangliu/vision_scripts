from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path
from typing import Optional


YOLO_SPLITS = ("train", "test")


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


def _reset_dir(path: Path) -> None:
    """
    清空并重建目录。

    如果 path 是 symbolic link，则删除 link。
    如果 path 是普通文件，则删除文件。
    如果 path 是真实目录，则递归删除。
    最后创建空目录。
    """
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            raise RuntimeError(f"Cannot reset unsupported path type: {path}")

    path.mkdir(parents=True, exist_ok=True)


def _read_first_nonempty_line(path: Path) -> Optional[str]:
    """
    读取文本文件第一行非空内容。

    如果文件为空或读取失败，返回 None。
    """
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    return line
    except OSError:
        return None

    return None


def _remove_existing_path(path: Path) -> None:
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


def _replace_symlink(link_path: Path, target_path: Path) -> None:
    """
    创建或替换 symbolic link。

    默认尽量创建相对路径 symbolic link，方便整体迁移。
    如果相对路径不可用，例如 Windows 跨盘符，则退化为绝对路径。
    """
    link_path.parent.mkdir(parents=True, exist_ok=True)
    _remove_existing_path(link_path)

    try:
        target = Path(os.path.relpath(target_path, link_path.parent))
    except ValueError:
        target = target_path

    link_path.symlink_to(target)


def _mirror_tree(src_dir: Path, dst_dir: Path) -> None:
    """
    将 src_dir 镜像复制到 dst_dir。

    - 保留目录结构；
    - 保留空目录；
    - 普通文件使用 shutil.copy2 复制；
    - 如果源文件中存在 symbolic link，则尽量保留为 symbolic link。
    """
    if not src_dir.is_dir():
        return

    dst_dir.mkdir(parents=True, exist_ok=True)

    for root, dirs, files in os.walk(src_dir, followlinks=False):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_dir)
        current_dst = dst_dir / rel_root
        current_dst.mkdir(parents=True, exist_ok=True)

        # 先创建目录项，保证空目录也被镜像出来。
        for name in dirs:
            (current_dst / name).mkdir(exist_ok=True)

        for name in files:
            src_file = root_path / name
            dst_file = current_dst / name

            if src_file.is_symlink():
                link_target = Path(os.readlink(src_file))
                if not link_target.is_absolute():
                    link_target = (src_file.parent / link_target).resolve()
                else:
                    link_target = link_target.resolve()

                _replace_symlink(dst_file, link_target)
            else:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)


def build_mirror_dataset_yolo(
    yolo_dataset_root: str,
    export_mirror_root: str,
    raw_img_root: str,
) -> None:
    """
    将 dataset_labelme2yolo_poly 生成的 YOLO dataset 转换为带图片 symbolic link 的镜像数据集。

    输入结构示例：
        yolo_dataset_root/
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

    其中 symbolic txt 文件内容示例：
        20260101_hkclr_train/part1/A.png

    输出结构示例：
        export_mirror_root/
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
            images/
                train/
                    00000000.png -> raw_img_root/20260101_hkclr_train/part1/A.png
                    00000001.jpeg -> raw_img_root/.../B.jpeg
                test/
                    00000002.jpg -> raw_img_root/.../C.jpg

    行为说明：
    - 会镜像 yolo_dataset_root 下的 symbolics/{split} 和 labels/{split}；
    - 会根据 symbolics/{split}/*.txt 创建 images/{split}/ 下的图片 symbolic link；
    - symbolic link 图片文件名规则：
          <symbolic txt 的 stem><原始图片后缀>
      例如：
          00000000.txt + A.png -> 00000000.png
    - 默认尽量创建相对路径 symbolic link，便于整体移动数据集；
    - 如果原始图片不存在，会发出 warning 并跳过，不会中断整个流程；
      如果你希望严格报错，可以把对应 warnings.warn 改成 raise；
    - 本函数会清空并重建：
          export_mirror_root/symbolics/train
          export_mirror_root/symbolics/test
          export_mirror_root/labels/train
          export_mirror_root/labels/test
          export_mirror_root/images/train
          export_mirror_root/images/test
    """
    yolo_root = Path(yolo_dataset_root).expanduser().resolve()
    out_root = Path(export_mirror_root).expanduser().resolve()
    img_root = Path(raw_img_root).expanduser().resolve()

    if not yolo_root.is_dir():
        raise FileNotFoundError(
            f"yolo_dataset_root does not exist or is not a directory: {yolo_root}"
        )

    if not img_root.is_dir():
        raise FileNotFoundError(
            f"raw_img_root does not exist or is not a directory: {img_root}"
        )

    if out_root.exists() and not out_root.is_dir():
        raise NotADirectoryError(
            f"export_mirror_root exists but is not a directory: {out_root}"
        )

    # 避免把镜像目录建在源 YOLO dataset 内部，否则可能自我镜像。
    if out_root == yolo_root or _is_relative_to(out_root, yolo_root):
        raise ValueError(
            "export_mirror_root must not be the same as, or inside, yolo_dataset_root."
        )

    # 避免直接把镜像根目录设成原始图片根目录。
    if out_root == img_root:
        raise ValueError(
            "export_mirror_root must not be the same as raw_img_root."
        )

    out_root.mkdir(parents=True, exist_ok=True)

    for split in YOLO_SPLITS:
        src_symbolics_dir = yolo_root / "symbolics" / split
        src_labels_dir = yolo_root / "labels" / split

        dst_symbolics_dir = out_root / "symbolics" / split
        dst_labels_dir = out_root / "labels" / split
        dst_images_dir = out_root / "images" / split

        # 清空目标目录，保证镜像结果干净、可复现。
        _reset_dir(dst_symbolics_dir)
        _reset_dir(dst_labels_dir)
        _reset_dir(dst_images_dir)

        # 1. 镜像 symbolics 目录。
        if src_symbolics_dir.is_dir():
            _mirror_tree(src_symbolics_dir, dst_symbolics_dir)
        else:
            warnings.warn(
                f"Symbolics split directory not found, skipped: {src_symbolics_dir}",
                RuntimeWarning,
                stacklevel=2,
            )

        # 2. 镜像 labels 目录。
        if src_labels_dir.is_dir():
            _mirror_tree(src_labels_dir, dst_labels_dir)
        else:
            warnings.warn(
                f"Labels split directory not found, skipped: {src_labels_dir}",
                RuntimeWarning,
                stacklevel=2,
            )

        # 3. 根据 symbolics txt 创建图片 symbolic link。
        if not src_symbolics_dir.is_dir():
            continue

        txt_paths = sorted(
            src_symbolics_dir.rglob("*.txt"),
            key=lambda p: p.relative_to(src_symbolics_dir).as_posix(),
        )

        for txt_src in txt_paths:
            # 保持在 symbolics/{split} 内部的相对路径结构。
            # 通常你是平铺的，例如：
            #   symbolics/train/00000000.txt
            # 但也兼容未来可能的子目录结构，例如：
            #   symbolics/train/sub/00000000.txt
            rel_txt_path = txt_src.relative_to(src_symbolics_dir)

            rel_img_text = _read_first_nonempty_line(txt_src)
            if rel_img_text is None:
                warnings.warn(
                    f"Empty or unreadable symbolic txt file, skipped: {txt_src}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            rel_img_path = Path(rel_img_text)

            # 按约定，txt 中记录的是相对于 raw_img_root 的路径。
            # 这里也兼容绝对路径，但仍会检查最终图片是否位于 raw_img_root 内。
            if rel_img_path.is_absolute():
                img_src = rel_img_path.resolve()
            else:
                img_src = (img_root / rel_img_path).resolve()

            if not _is_relative_to(img_src, img_root):
                warnings.warn(
                    f"Image path escapes raw_img_root, skipped. "
                    f"txt={txt_src}, resolved_image={img_src}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            if not img_src.is_file():
                warnings.warn(
                    f"Raw image not found, skipped. "
                    f"txt={txt_src}, expected_image={img_src}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            # 生成图片 symbolic link：
            #   symbolics/train/00000000.txt
            #   + raw image A.png
            #   => images/train/00000000.png
            img_dst = dst_images_dir / rel_txt_path.with_suffix(img_src.suffix)

            try:
                _replace_symlink(
                    link_path=img_dst,
                    target_path=img_src,
                )
            except Exception as exc:
                warnings.warn(
                    f"Failed to create image symbolic link. "
                    f"link={img_dst}, target={img_src}, error={exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue