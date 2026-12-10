import os

import cv2
import numpy as np
from numpy.typing import NDArray

# 支持的图片扩展名（可按需增删）
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------- #
# 1. 调整单张图片亮度
# ---------------------------------------------------------------- #
def alter_brightness_img(
    bgr: NDArray[np.uint8],
    ratio: float,
) -> NDArray[np.uint8]:
    """
    调整单张图片的亮度。

    Parameters
    ----------
    bgr : NDArray[np.uint8]
        BGR 图片，形状 (H, W, 3)，dtype=uint8。
    ratio : float
        亮度调整系数，必须为正：
        - 0.1  -> 调整为原图亮度的 10%
        - 1.0  -> 保持原图
        - 1.1  -> 调整为原图亮度的 110%

    Returns
    -------
    altered_bgr : NDArray[np.uint8]
        调整亮度后的图片，形状与 dtype 同输入。
    """
    if not isinstance(ratio, (int, float)) or ratio <= 0:
        raise ValueError(f"ratio 必须为正数，当前为: {ratio!r}")
    if bgr is None or bgr.dtype != np.uint8:
        raise ValueError("bgr 必须是 dtype=uint8 的图片数组")

    # 先转 float32 做乘法（避免 uint8 溢出），再裁剪回 [0, 255] 并四舍五入
    altered = bgr.astype(np.float32) * float(ratio)
    altered = np.clip(altered, 0, 255)
    return np.rint(altered).astype(np.uint8)


# ---------------------------------------------------------------- #
# 内部工具：兼容中文 / 非 ASCII 路径的读写
# ---------------------------------------------------------------- #
def _imread(path: str) -> NDArray[np.uint8] | None:
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)  # BGR, 3 通道


def _imwrite(path: str, img: NDArray[np.uint8]) -> None:
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"图片编码失败: {path}")
    buf.tofile(path)


# ---------------------------------------------------------------- #
# 2. 调整一个文件夹下所有图片的亮度
# ---------------------------------------------------------------- #
def alter_brightness_folder(
    src_root: str,
    dst_root: str,
    ratio: float,
) -> None:
    """
    递归调整 src_root 下所有图片的亮度，并按相同的相对路径结构
    保存到 dst_root 中。

    Parameters
    ----------
    src_root : str
        待处理图片的根路径。
    dst_root : str
        处理后图片的保存根路径（不存在会自动创建）。
    ratio : float
        亮度调整系数，含义同 alter_brightness_img。
    """
    if not isinstance(ratio, (int, float)) or ratio <= 0:
        raise ValueError(f"ratio 必须为正数，当前为: {ratio!r}")

    src_root = os.path.abspath(src_root)
    dst_root = os.path.abspath(dst_root)

    if not os.path.isdir(src_root):
        raise NotADirectoryError(f"src_root 不是有效目录: {src_root}")
    if src_root == dst_root:
        raise ValueError("src_root 与 dst_root 不能相同，否则会覆盖原图")

    for dirpath, _dirnames, filenames in os.walk(src_root):
        rel_dir = os.path.relpath(dirpath, src_root)
        out_dir = os.path.join(dst_root, rel_dir)
        os.makedirs(out_dir, exist_ok=True)

        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext not in _IMG_EXTS:
                continue

            src_path = os.path.join(dirpath, name)
            bgr = _imread(src_path)
            if bgr is None:
                print(f"[WARN] 无法读取图片，已跳过: {src_path}")
                continue

            altered = alter_brightness_img(bgr, ratio)
            _imwrite(os.path.join(out_dir, name), altered)