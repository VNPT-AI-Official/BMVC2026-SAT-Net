import json
import os
import collections

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

_PREDEFINED_SPLITS_THYROID_XL_SEMSEG = {
    "thyroid_xl_train_sem_seg": ("thyroid_git/train", "train_annotations.json"),
    "thyroid_xl_test_sem_seg": ("thyroid_git/test", "test_annotations.json"),
    "thyroid_xl_test_private_sem_seg": ("thyroid_git/test_private", "test_annotations.json")
}

def load_thyroid_xl_semseg_json(json_file, image_dir):
    with PathManager.open(json_file) as f:
        json_info = json.load(f)
    
    anno_images = json_info['images']
    anno_patients = json_info.get('info', {})
    anno_annotations = json_info['annotations']

    anno_image_dict = {ann['id']: ann for ann in anno_images}
    categories = json_info['categories']
    categories_dict = {cat['id']: cat['name'] for cat in categories}

    ret = []
    for ann in anno_annotations:
        image_id = ann['image_id']
        image_annotation = anno_image_dict[image_id]
        image_file_name = image_annotation['file_name']
        patient_id = image_file_name.split('_')[0]
        patient_annotation = anno_patients.get(patient_id, {})
        ret.append(
            {
                "file_name": os.path.join(image_dir, image_file_name),
                "image_id": image_id,
                "patient_id": patient_id,
                "patient_annotation": patient_annotation,
                "segments_info": ann,
                "width": image_annotation['width'],
                "height": image_annotation['height'],
                "image_info": image_annotation,
                "categories": categories_dict,
            }
        )
    return ret

def get_metadata(json_file):
    with PathManager.open(json_file) as f:
        json_info = json.load(f)
    
    categories = json_info['categories']
    meta = {}
    meta['classes'] = {cat['name']: cat['id'] for cat in categories}
    return meta

def register_thyroid_xl_semseg(name, metadata, image_root, json_file):
    semseg_name = name
    DatasetCatalog.register(
        semseg_name,
        lambda: load_thyroid_xl_semseg_json(json_file, image_root),
    )
    MetadataCatalog.get(semseg_name).set(
        image_root=image_root,
        json_file=json_file,
        evaluator_type="grounding_refcoco",
        ignore_label=-1,
        **metadata,
    )

def register_all_thyroid_xl_semseg(root):
    for prefix, (data_dir, json_file) in _PREDEFINED_SPLITS_THYROID_XL_SEMSEG.items():
        register_thyroid_xl_semseg(
            prefix,
            get_metadata(os.path.join(root, data_dir, json_file)),
            os.path.join(root, data_dir, "images"),
            os.path.join(root, data_dir, json_file),
        )

_root = os.getenv("DATASET", "xdecoder_data")
register_all_thyroid_xl_semseg(_root)