from typing import Protocol, Union, TypedDict

import numpy as np
from numpy.typing import NDArray


# 支持的图片后缀
IMG_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", 
}


class DetectResultT(TypedDict):
    cat_ids: NDArray[np.integer] # shape (N, )
    confs: NDArray[np.floating] # shape (N, )
    bboxes: NDArray[np.integer] # shape (N, 4), x1y1x2y2


class SegmentResultT(TypedDict):
    cat_ids: NDArray[np.integer] # shape (N, )
    confs: NDArray[np.floating] # shape (N, )
    bboxes: NDArray[np.integer] # shape (N, 4), x1y1x2y2
    masks: NDArray[np.uint8] # shape (N, img_h, img_w), 0/255


class DetectorT(Protocol):
    def detect(self, bgr: NDArray[np.uint8]) -> DetectResultT:
        ...


class SegmenterT(Protocol):
    def segment(self, bgr: NDArray[np.uint8]) -> SegmentResultT:
        ...
