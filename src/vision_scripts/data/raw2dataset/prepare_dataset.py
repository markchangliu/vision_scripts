import os
from typing import Literal

from .raw2labelme import pack_raw_to_labelme_dataset
from .labelme2yolo import dataset_labelme2yolo
from .mirror_labelme import build_mirror_dataset_labelme
from .mirror_yolo import build_mirror_dataset_yolo


def prepare_dataset(
    raw_img_root: str,
    raw_label_root: str,
    dst_dataset_root: str,
    cat_name_id_dict: dict[str, int],
    shape_type: Literal["poly", "bbox"]
) -> None:
    dst_labelme_root = os.path.join(dst_dataset_root, "labelme")
    dst_labelme_mirror_root = os.path.join(dst_dataset_root, "labelme_mirror")
    dst_yolo_root = os.path.join(dst_dataset_root, "yolo")
    dst_yolo_mirror_root = os.path.join(dst_dataset_root, "yolo_mirror")
    
    pack_raw_to_labelme_dataset(
        raw_img_root,
        raw_label_root,
        dst_labelme_root
    )

    build_mirror_dataset_labelme(
        dst_labelme_root,
        raw_img_root,
        dst_labelme_mirror_root
    )

    dataset_labelme2yolo(
        dst_labelme_root,
        dst_yolo_root,
        cat_name_id_dict,
        shape_type
    )

    build_mirror_dataset_yolo(
        dst_yolo_root,
        dst_yolo_mirror_root,
        raw_img_root
    )