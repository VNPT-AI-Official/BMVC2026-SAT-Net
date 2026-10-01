import json
import os
import collections
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

_PREDEFINE_SPLITS_TN3K = {
    "tn3k_train_fold0": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold0.json",
        "split_name": "train",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_val_fold0": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold0.json",
        "split_name": "val",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_train_fold1": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold1.json",
        "split_name": "train",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_val_fold1": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold1.json",
        "split_name": "val",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_train_fold2": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold2.json",
        "split_name": "train",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_val_fold2": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold2.json",
        "split_name": "val",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_train_fold3": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold3.json",
        "split_name": "train",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_val_fold3": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold3.json",
        "split_name": "val",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_train_fold4": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold4.json",
        "split_name": "train",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_val_fold4": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold4.json",
        "split_name": "val",
        "label_file": "tn3k/label4trainval.csv"
    },
    "tn3k_trainval_fold0": {
        "image_dir": "tn3k/trainval-image",
        "mask_dir": "tn3k/trainval-mask",
        "split_file": "tn3k/tn3k-trainval-fold0.json",
        "split_name": "trainval",
        "label_file": "tn3k/label4trainval.csv"
    },
   "tn3k_test": {
        "image_dir": "tn3k/test-image",
        "mask_dir": "tn3k/test-mask",
        "split_file": "tn3k/test.json",
        "label_file": "tn3k/label4test.csv"
   }
}

import csv

def load_tn3k_json(image_dir, mask_dir, split_file, label_file, split_name):
    print("Loading TN3K: ", split_name)
    # read label file
    all_items = {}
    if os.path.exists(label_file):
        with open(label_file, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    key = row[0].split(".")[0]
                    all_items[key] = row[0], int(row[1])
                elif len(row) == 1:
                    if row[0].strip() == "":
                        continue
                    key = row[0].split(".")[0]
                    all_items[key] = row[0], 0
    else:
        # fallback
        raise FileNotFoundError(f"Label file not found: {label_file}")

    indices = None
    if os.path.exists(split_file):
        try:
            with open(split_file, "r") as f:
                split_dict = json.load(f)
            
            if "trainval" in split_name:
                key = "trainval"
            elif "val" in split_name:
                key = "val"
            elif "test" in split_name:
                key = "test"
            else:
                key = "train"
                            
            if key == "trainval":
                indices = split_dict.get("train", []) + split_dict.get("val", [])
            else:
                indices = split_dict.get(key, None)
            if indices:
                print(f"Found {len(indices)} images in {split_name}")
            
        except Exception:
            raise Exception(f"Split file not found: {split_file}")
    else:
        indices = list(all_items.keys())
        print(f"Found {len(indices)} images in {split_name}")
    ret = []
    for idx in indices:
        idx = str(idx).zfill(4)    
        filename, label = all_items[idx]
        image_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)
        
        # Check if they exist
        if not os.path.isfile(image_path) or not os.path.isfile(mask_path):
            continue

        ret.append({
            "file_name": image_path,
            "sem_seg_file_name": mask_path,
            "label_name": mask_path,
            "label": label,
            "image_id": os.path.splitext(filename)[0]
        })

    return ret


def register_tn3k(name, metadata, image_dir, mask_dir, split_file, label_file):
    DatasetCatalog.register(
        name,
        lambda n=name, i=image_dir, m=mask_dir, s=split_file, l=label_file: load_tn3k_json(i, m, s, l, n),
    )
    MetadataCatalog.get(name).set(
        image_root=image_dir,
        sem_seg_root=mask_dir,
        label_dir=mask_dir, # fallback for other mappers
        split_file=split_file,
        evaluator_type="grounding_tn3k",
        ignore_label=255,
        **metadata,
    )

def register_all_tn3k(root):
    # Metadata for binary segmentation
    metadata = {
        "classes": ["benign", "malignant"]
    }
    for prefix, data in _PREDEFINE_SPLITS_TN3K.items():
        register_tn3k(
            prefix,
            metadata,
            os.path.join(root, data["image_dir"]),
            os.path.join(root, data["mask_dir"]),
            os.path.join(root, data["split_file"]),
            os.path.join(root, data["label_file"])
        )

_root = os.getenv("DATASET", "xdecoder_data")
register_all_tn3k(_root)