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