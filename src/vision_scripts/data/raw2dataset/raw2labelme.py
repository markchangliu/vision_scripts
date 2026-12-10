from __future__ import annotations

import re
import shutil
import warnings
from pathlib import Path
from typing import Iterator

# 常见图片后缀，可按需扩展
IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

# 识别 batch 名中的 train / test 字段
# 这里把非英文字母都视为分隔符，因此支持：
# xxx_train, xxx-test, xxx.test, train2026, 2026test 等
_TEST_RE = re.compile(r"(?:^|[^a-zA-Z])test(?:[^a-zA-Z]|$)", re.IGNORECASE)
_TRAIN_RE = re.compile(r"(?:^|[^a-zA-Z])train(?:[^a-zA-Z]|$)", re.IGNORECASE)


def _infer_split_from_batch_name(batch_name: str) -> str:
    """
    根据 batch 文件夹名判断 split。

    规则：
    - 包含独立的 test 字段 -> test
    - 否则包含独立的 train 字段 -> train
    - 都没有 -> train
    """
    if _TEST_RE.search(batch_name):
        return "test"
    if _TRAIN_RE.search(batch_name):
        return "train"
    return "train"


def _iter_image_files(root: Path) -> Iterator[Path]:
    """
    递归遍历 root 下的图片文件。
    """
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def _reset_dir(path: Path) -> None:
    """
    清空并重建目录，保证导出结果可复现。
    """
    if path.exists():
        if not path.is_dir():
            raise NotADirectoryError(f"Expected a directory, but got: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def pack_raw_to_labelme_dataset(
    raw_img_root: str,
    raw_label_root: str,
    export_root: str,
) -> None:
    """
    根据文件名/目录结构，将原始图片和 labelme 标注打包成 train/test 数据集。

    目录假设：
        raw_img_root/
            20260101_hkclr_train/
                ...任意深度.../A.png
            20260101_hkclr_test/
                ...任意深度.../B.jpeg

        raw_label_root/
            20260101_hkclr_train/
                ...任意深度.../A.json
            20260101_hkclr_test/
                ...任意深度.../B.json

    导出结构：
        export_root/
            train/
                00000000.txt
                00000000.json   # 如果有标注
                00000001.txt
                ...
            test/
                00000010.txt
                00000010.json
                ...

    txt 文件内容示例：
        20260101_hkclr_train/sub/dir/A.png

    注意：
    - 只处理 raw_label_root 下存在的一级 batch 目录；
    - 实际样本以 raw_img_root 中存在的图片为准；
    - 如果图片没有对应 labelme json，则只生成 txt，不生成 json；
    - 每次运行会清空 export_root/train 和 export_root/test。
    """
    img_root = Path(raw_img_root).expanduser().resolve()
    label_root = Path(raw_label_root).expanduser().resolve()
    export_path = Path(export_root).expanduser().resolve()

    if not img_root.is_dir():
        raise FileNotFoundError(f"raw_img_root does not exist or is not a directory: {img_root}")

    if not label_root.is_dir():
        raise FileNotFoundError(f"raw_label_root does not exist or is not a directory: {label_root}")

    if export_path.exists() and not export_path.is_dir():
        raise NotADirectoryError(f"export_root exists but is not a directory: {export_path}")

    # 防止误删原始数据目录
    if export_path == img_root or export_path == label_root:
        raise ValueError("export_root must not be the same as raw_img_root or raw_label_root.")

    export_path.mkdir(parents=True, exist_ok=True)

    train_dir = export_path / "train"
    test_dir = export_path / "test"

    # 清空旧的 train/test，避免历史文件污染
    _reset_dir(train_dir)
    _reset_dir(test_dir)

    # raw_label_root 下的一级目录即为需要包含的 batch
    batch_dirs = sorted(
        (
            p
            for p in label_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ),
        key=lambda p: p.name,
    )

    global_index = 0

    for label_batch_dir in batch_dirs:
        batch_name = label_batch_dir.name
        img_batch_dir = img_root / batch_name

        if not img_batch_dir.is_dir():
            warnings.warn(
                f"Batch '{batch_name}' exists in raw_label_root "
                f"but not found in raw_img_root; skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        split = _infer_split_from_batch_name(batch_name)
        out_dir = test_dir if split == "test" else train_dir

        # 收集该 batch 下所有图片，并按相对路径排序，保证全局序号稳定可复现
        image_paths = sorted(
            _iter_image_files(img_batch_dir),
            key=lambda p: p.relative_to(img_root).as_posix(),
        )

        for img_path in image_paths:
            # 图片相对于 raw_img_root 的路径，例如：
            # 20260101_hkclr_train/sub/A.png
            rel_img_path = img_path.relative_to(img_root).as_posix()

            # 全局序号文件名，例如 00000000
            file_stem = f"{global_index:08d}"

            # 生成 txt 链接文件
            txt_path = out_dir / f"{file_stem}.txt"
            txt_path.write_text(rel_img_path + "\n", encoding="utf-8")

            # 根据相同相对路径寻找 labelme json
            # 例如：
            # raw_img_root/20260101_hkclr_train/sub/A.png
            # -> raw_label_root/20260101_hkclr_train/sub/A.json
            label_json_path = (label_root / rel_img_path).with_suffix(".json")

            if label_json_path.is_file():
                dst_json_path = out_dir / f"{file_stem}.json"
                shutil.copy2(label_json_path, dst_json_path)

            # 无论是否有 json，都占用一个全局序号
            global_index += 1