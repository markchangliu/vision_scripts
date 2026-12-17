from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal


def get_files_with_suffixes(
    src_root: str,
    dst_root: str,
    suffixes: list[str],
    mode: Literal["move", "copy"],
) -> None:
    """
    递归扫描 src_root，把所有后缀名命中 suffixes 的文件，
    拷贝（copy）或移动（move）到 dst_root 下，平铺存放，
    并按照 1、2、3… 的顺序重命名（仅重命名 stem，后缀保持原样）。

    Args:
        src_root: 来源根路径，深度不限。
        dst_root: 目的地根路径，不存在会自动创建。
        suffixes: 需要处理的后缀列表，如 [".jpg", ".png"]；
                  不带点也可以（"jpg"），大小写不敏感。
        mode:     "copy" 表示拷贝，"move" 表示移动。

    Raises:
        ValueError:        mode 非法或 suffixes 为空。
        NotADirectoryError: src_root 不是目录。
    """
    if mode not in ("move", "copy"):
        raise ValueError(f"mode 必须是 'move' 或 'copy'，收到 {mode!r}")

    src = Path(src_root).resolve()
    dst = Path(dst_root).resolve()

    if not src.is_dir():
        raise NotADirectoryError(f"src_root 不是目录: {src}")

    # 规范化后缀：统一小写、补上点
    norm_suffixes: set[str] = set()
    for s in suffixes:
        # s = s.strip().lower()
        # if not s:
        #     continue
        # if not s.startswith("."):
        #     s = "." + s
        norm_suffixes.add(s)

    if not norm_suffixes:
        raise ValueError("suffixes 为空，没有任何需要处理的文件")

    dst.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 收集待处理的文件 ----------
    files: list[Path] = []
    for root, dirs, filenames in os.walk(src):
        root_path = Path(root)

        # 剪枝：如果 dst_root 恰好位于 src_root 内部，跳过它，
        # 避免把刚拷进去的文件再次处理（无限循环）。
        dirs[:] = [
            d for d in dirs
            if (root_path / d).resolve() != dst
        ]

        for name in filenames:
            p = root_path / name
            if p.resolve() == dst:          # 防御性检查（极端情况）
                continue
            # if p.suffix.lower() in norm_suffixes:
            #     files.append(p)
            if str(p).endswith(tuple(norm_suffixes)):
                files.append(p)

    # 保证顺序稳定、结果可复现
    files.sort()

    # ---------- 2. 逐个处理 ----------
    op = shutil.move if mode == "move" else shutil.copy2
    next_index = 1

    for f in files:
        # 找一个不冲突的序号（避免覆盖 dst 中已存在的文件）
        while True:
            target = dst / f"{next_index}{f.suffix}"
            next_index += 1
            if not target.exists():
                break

        op(str(f), str(target))


from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal
import shutil


def _iter_files(root: Path) -> Iterable[Path]:
    """递归遍历 root 下的所有文件。"""
    for p in root.rglob("*"):
        if p.is_file():
            yield p


def _normalize_suffixes(suffixes: Iterable[str]) -> set[str]:
    """
    规范化后缀列表：
    - 大小写不敏感
    - 统一成带点的形式（"mp4" -> ".mp4"，".MP4" -> ".mp4"）
    - 空字符串 "" 保留，用于匹配无后缀文件
    """
    out: set[str] = set()
    for s in suffixes:
        if s == "":
            out.add("")
            continue
        s = s.strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = "." + s
        out.add(s)
    return out


def _unique_dst(dst: Path) -> Path:
    """若目标路径已存在，则自动加编号避免覆盖，例如 abc.mp4 -> abc_1.mp4。"""
    if not dst.exists():
        return dst
    stem, suffix = dst.stem, dst.suffix
    parent = dst.parent
    i = 1
    while True:
        cand = parent / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def get_files_by_another_folder(
    src_root: str,
    another_root: str,
    dst_root: str,
    suffixes: list[str],
    mode: Literal["move", "copy"],
) -> None:
    """
    根据 another_root 下的文件名 stem 列表，从 src_root 中筛选
    后缀在 suffixes 中的文件，并移动或拷贝到 dst_root。

    :param src_root:     源根目录 A
    :param another_root: 参考根目录 B（用它的所有文件名 stem 建立目标列表）
    :param dst_root:     目标根目录
    :param suffixes:     后缀列表，例如 [".mp4", "mkv"]，带不带点都行，大小写不敏感
    :param mode:         "move" 或 "copy"
    """
    if mode not in ("move", "copy"):
        raise ValueError(f"mode 必须是 'move' 或 'copy'，当前: {mode!r}")

    src_root_p = Path(src_root)
    another_root_p = Path(another_root)
    dst_root_p = Path(dst_root)

    if not src_root_p.is_dir():
        raise NotADirectoryError(f"src_root 不存在或不是文件夹: {src_root_p}")
    if not another_root_p.is_dir():
        raise NotADirectoryError(f"another_root 不存在或不是文件夹: {another_root_p}")

    # 1) 扫描 B，收集所有文件的 stem（无后缀名）
    #    例如 "abc.mp4" -> "abc"；"abc.tar.gz" -> "abc.tar"
    stem_set: set[str] = {f.stem for f in _iter_files(another_root_p)}
    if not stem_set:
        return

    # 2) 规范化后缀列表
    suffix_set = _normalize_suffixes(suffixes)
    if not suffix_set:
        return

    # 3) 扫描 A，筛选匹配文件
    matched: list[Path] = []
    for f in _iter_files(src_root_p):
        if f.suffix.lower() in suffix_set and f.stem in stem_set:
            matched.append(f)

    # 4) 执行 move / copy
    dst_root_p.mkdir(parents=True, exist_ok=True)

    for f in matched:
        target = _unique_dst(dst_root_p / f.name)

        # 源文件与目标位置相同，跳过（避免 move 报错）
        try:
            if f.resolve() == target.resolve():
                continue
        except FileNotFoundError:
            pass

        if mode == "copy":
            shutil.copy2(f, target)   # 保留元数据
        else:
            shutil.move(str(f), str(target))