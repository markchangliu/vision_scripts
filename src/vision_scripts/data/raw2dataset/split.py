import os
import shutil
import random
from pathlib import Path


def split_train_test(
    img_root: str,
    train_ratio: float,
    export_train_root: str,
    export_test_root: str,
    with_labelme_flag: bool,
    shuffle_flag: bool,
    seed: int,
) -> None:
    """
    将多个图片根目录下的图片按文件夹独立划分为训练集和测试集。

    划分规则：
      - 以每个「文件夹」为单位独立划分，文件夹之间互不干扰；
      - train 数量向下取整 n_train = floor(n_total * train_ratio)，
        剩余归 test，因此取整偏向 test；
      - 输出路径保留 img_root 的目录名与内部相对路径，例如
        img_rootA/sub/x.png -> export_train_root/img_rootA/sub/x.png
        或 export_test_root/img_rootA/sub/x.png；
      - with_labelme_flag=True 时，若图片同目录存在同名 .json，则一并复制。

    Args:
        img_roots:         图片根路径列表，每个路径深度不定。
        train_ratio:       训练集比重，取值 0~1。
        export_train_root: 导出的训练集根路径。
        export_test_root:  导出的测试集根路径。
        with_labelme_flag: 是否同时迁移同名的 labelme json 标注文件。
        shuffle_flag:      是否在划分前打乱每个文件夹内的图片顺序。
    """
    random.seed(seed)
    
    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.gif'}

    img_root_path = Path(img_root).resolve()
    img_root_name = img_root_path.name  # 作为导出时的第一级目录名

    # os.walk 自顶向下遍历所有层级的文件夹
    for dirpath, _, filenames in os.walk(img_root_path):
        # 仅收集「当前目录」下的图片文件（不递归进子目录，子目录由 os.walk 单独访问）
        images = sorted(
            [f for f in filenames if Path(f).suffix.lower() in IMG_EXTS]
        )
        if not images:
            continue

        if shuffle_flag:
            random.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * train_ratio)   # 向下取整 → 偏向 test

        train_images = images[:n_train]
        test_images = images[n_train:]

        # 当前目录相对于 img_root 的路径（若在 img_root 根下则为 "."）
        rel_dir = Path(dirpath).relative_to(img_root_path)

        train_export_dir = Path(export_train_root) / rel_dir
        test_export_dir = Path(export_test_root) / rel_dir

        for img_name in train_images:
            _copy_sample(Path(dirpath) / img_name,
                            train_export_dir / img_name,
                            with_labelme_flag)

        for img_name in test_images:
            _copy_sample(Path(dirpath) / img_name,
                            test_export_dir / img_name,
                            with_labelme_flag)


def _copy_sample(src_img: Path, dst_img: Path, with_labelme: bool) -> None:
    """复制单张图片；若 with_labelme 为 True 且同名 .json 存在，则一并复制。"""
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_img, dst_img)

    if with_labelme:
        json_name = src_img.stem + '.json'
        src_json = src_img.parent / json_name
        if src_json.exists():
            dst_json = dst_img.parent / json_name
            shutil.copy2(src_json, dst_json)