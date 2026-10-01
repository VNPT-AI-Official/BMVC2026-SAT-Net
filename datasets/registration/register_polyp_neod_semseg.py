import json
import os
import collections

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager
from pandas import read_csv


# Each integer entry in pixel_balance_labels represents 1/PIXEL_BALANCE_SCALE
# of the (unit-square normalized) image area covered by that class. The list
# is then consumed by DatasetFromList's list-mode balance sampler, which
# reduces to: weight_image = Σ_i W_i × (pixels_i_in_image / pixels_i_in_dataset).
PIXEL_BALANCE_SCALE = 10000


def _polygon_area(vertices):
    n = len(vertices)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = vertices[i].get("x", 0.0), vertices[i].get("y", 0.0)
        x2, y2 = vertices[(i + 1) % n].get("x", 0.0), vertices[(i + 1) % n].get("y", 0.0)
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _polygon_vertices(container):
    # Two annotation formats in the wild:
    #   - neo_polyp_large: polygon under  region["border"]["vertices"]
    #   - neods (small):   polygon under  region["region"]["vertices"]
    if not isinstance(container, dict):
        return container or []
    return (
        container.get("border", {}).get("vertices")
        or container.get("region", {}).get("vertices")
        or container.get("vertices")
        or []
    )


def _compute_class_areas(region_list, class_mapping):
    areas = collections.defaultdict(float)
    for region in region_list:
        color = region.get("label", {}).get("color", None)
        _, class_id = class_mapping.get(color, (None, None))
        if class_id is None or class_id < 0:
            continue
        area = _polygon_area(_polygon_vertices(region))
        for hole in region.get("holes", []) or []:
            area -= _polygon_area(_polygon_vertices(hole))
        if area > 0:
            areas[class_id] += area
    return dict(areas)


def _build_pixel_balance_labels(class_areas):
    labels = []
    for class_id, area in class_areas.items():
        n_buckets = int(round(area * PIXEL_BALANCE_SCALE))
        if n_buckets > 0:
            labels.extend([class_id] * n_buckets)
    return labels


_PREDEFINED_SPLITS_POLYP_NEOD_SEMSEG = {
    "neopolyp_train_sem_seg": {
        "split": "Train",
        "image_dir": "neods/images",
        "label_dir": "neods/label_images",
        "metadata_dir": "neods/metadata",
        "split_file": "neods/data_split.csv",
        "split_column": "Data split",
        "image_column": "Tên file ảnh trong dataset",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
    },
    "neopolyp_test_sem_seg": {
        "split": "Test",
        "image_dir": "neods/images",
        "label_dir": "neods/label_images",
        "metadata_dir": "neods/metadata",
        "split_file": "neods/data_split.csv",
        "split_column": "Data split",
        "image_column": "Tên file ảnh trong dataset",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
    },
    # Physically-oversampled variant produced by oversample_neopolyp.py.
    # Train set has duplicates so per-class total area is balanced; test set is
    # a single copy of the originals.
    "neopolyp_over_balanced_train_sem_seg": {
        "split": "Train",
        "image_dir": "neopolyp_oversampled/images",
        "label_dir": "neopolyp_oversampled/label_images",
        "metadata_dir": "neopolyp_oversampled/metadata",
        "split_file": "neopolyp_oversampled/data_split.csv",
        "split_column": "Data split",
        "image_column": "Tên file ảnh trong dataset",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
    },
    "neopolyp_over_balanced_test_sem_seg": {
        "split": "Test",
        "image_dir": "neopolyp_oversampled/images",
        "label_dir": "neopolyp_oversampled/label_images",
        "metadata_dir": "neopolyp_oversampled/metadata",
        "split_file": "neopolyp_oversampled/data_split.csv",
        "split_column": "Data split",
        "image_column": "Tên file ảnh trong dataset",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
    },
}

_PREDEFINED_SPLITS_POLYP_NEOD_SEMSEG_LARGE = {
    "neopolyp_large_train_semseg": {
        "split": "Train",
        "image_dir": "neo_polyp_large/images",
        "label_dir": "neo_polyp_large/label_images",
        "metadata_dir": "neo_polyp_large/metadata",
        "split_file": "neo_polyp_large/split_neo_final.json",
        "split_key": "train",
        "image_key": "images",
        "label_key": "masks",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
        "unknown_file": "neo_polyp_large/unknown_images.json",
    },
    "neopolyp_large_test_semseg": {
        "split": "Test",
        "image_dir": "neo_polyp_large/images",
        "label_dir": "neo_polyp_large/label_images",
        "metadata_dir": "neo_polyp_large/metadata",
        "split_file": "neo_polyp_large/split_neo_final.json",
        "split_key": "test",
        "image_key": "images",
        "label_key": "masks",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
        "unknown_file": "neo_polyp_large/unknown_images.json",
    },
    # Physically-oversampled variant produced by oversample_neopolyp_large.py.
    # Train set has duplicates so per-class total area is balanced; test set is
    # a single copy of the originals (file-for-file identical to the original
    # test split, just stored under the new root for self-containment).
    "neopolyp_large_over_balanced_train_semseg": {
        "split": "Train",
        "image_dir": "neopolyp_large_oversampled/images",
        "label_dir": "neopolyp_large_oversampled/label_images",
        "metadata_dir": "neopolyp_large_oversampled/metadata",
        "split_file": "neopolyp_large_oversampled/split_neo_final.json",
        "split_key": "train",
        "image_key": "images",
        "label_key": "masks",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
        "unknown_file": "neopolyp_large_oversampled/unknown_images.json",
    },
    "neopolyp_large_over_balanced_test_semseg": {
        "split": "Test",
        "image_dir": "neopolyp_large_oversampled/images",
        "label_dir": "neopolyp_large_oversampled/label_images",
        "metadata_dir": "neopolyp_large_oversampled/metadata",
        "split_file": "neopolyp_large_oversampled/split_neo_final.json",
        "split_key": "test",
        "image_key": "images",
        "label_key": "masks",
        "class_mapping": {
            "#ff0000": ("malignant", 1),
            "#00ff00": ("benign", 0),
            "#ffff00": ("undefined", -1),
        },
        "unknown_file": "neopolyp_large_oversampled/unknown_images.json",
    },
}


def load_polyp_neod_semseg(image_dir, label_dir, metadata_dir, image_names, class_mapping):
    ret = []
    n_empty_balance = 0
    for image_name in image_names:
        image_path = os.path.join(image_dir, image_name)
        label_name = os.path.splitext(image_name)[0] + ".png"
        label_path = os.path.join(label_dir, label_name)
        metadata_path = os.path.join(metadata_dir, label_name.replace(".png", ".json"))
        assert PathManager.isfile(image_path), f"Image {image_path} not found"
        assert PathManager.isfile(label_path), f"Label {label_path} not found"
        assert PathManager.isfile(metadata_path), f"Metadata {metadata_path} not found"

        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"Error loading metadata from {metadata_path}: {e}")
            exit()
        region_list = metadata.get('region_list', []) or metadata.get('polypRegions', [])
        labels = []
        for region in region_list:
            label = region.get('label', {}).get('color', None)
            _, label_id = class_mapping.get(label, (None, None))
            if label_id is None:
                continue
            labels.append(label_id)

        class_areas = _compute_class_areas(region_list, class_mapping)
        pixel_balance_labels = _build_pixel_balance_labels(class_areas)
        if not pixel_balance_labels:
            # No valid mask region — fall back to one bucket of class 0 so the
            # list-mode sampler doesn't end up with a zero weight for this image.
            pixel_balance_labels = [0]
            n_empty_balance += 1
        # print(image_dir, pixel_balance_labels)

        ret.append(
            {
                "file_name": image_path,
                "label_name": label_path,
                "metadata_path": metadata_path,
                "class_mapping": class_mapping,
                "labels": labels,
                "pixel_balance_labels": pixel_balance_labels,
            }
        )
    if n_empty_balance > 0:
        print(
            f"[balance_sampler] {n_empty_balance}/{len(ret)} images had no valid mask region "
            f"and got a [0] fallback in pixel_balance_labels."
        )
    return ret


def load_neopolyp_large_semseg(
    image_dir, label_dir, metadata_dir, split_data, image_key, label_key, class_mapping, unknown_data
):
    ret = []
    n_empty_balance = 0
    image_names = split_data[image_key]
    label_names = split_data[label_key]
    print(
        f"Found {len(image_names)} images and {len(label_names)} labels and {len(unknown_data)} unknown images"
    )
    assert len(image_names) == len(
        label_names
    ), f"Image and label names have different lengths"
    for image_name, label_name in zip(image_names, label_names):
        
        image_name = os.path.basename(image_name)
        label_name = os.path.basename(label_name)
        if label_name in unknown_data:  # skip unknown images
            continue
        image_path = os.path.join(image_dir, image_name)
        label_path = os.path.join(label_dir, label_name)
        metadata_path = os.path.join(metadata_dir, label_name.replace(".png", ".json"))
        assert PathManager.isfile(image_path), f"Image {image_path} not found"
        assert PathManager.isfile(label_path), f"Label {label_path} not found"
        assert PathManager.isfile(metadata_path), f"Metadata {metadata_path} not found"
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"Error loading metadata from {metadata_path}: {e}")
            exit()
        labels = []
        region_list = metadata.get('region_list', []) or metadata.get('polypRegions', [])
        for region in region_list:
            label = region.get('label', {}).get('color', None)
            label_name, label_id = class_mapping.get(label, (None, None))
            if label_id is None:
                continue
            labels.append(label_id)

        class_areas = _compute_class_areas(region_list, class_mapping)
        pixel_balance_labels = _build_pixel_balance_labels(class_areas)
        if not pixel_balance_labels:
            # No valid mask region — fall back to one bucket of class 0 so the
            # list-mode sampler doesn't end up with a zero weight for this image.
            pixel_balance_labels = [0]
            n_empty_balance += 1

        ret.append(
            {
                "file_name": image_path,
                "label_name": label_path,
                "metadata_path": metadata_path,
                "class_mapping": class_mapping,
                "labels": labels,
                "pixel_balance_labels": pixel_balance_labels,
            }
        )
    if n_empty_balance > 0:
        print(
            f"[balance_sampler] {n_empty_balance}/{len(ret)} images had no valid mask region "
            f"and got a [0] fallback in pixel_balance_labels."
        )
    return ret


def register_polyp_neod_semseg(
    name,
    class_mapping,
    image_dir,
    label_dir,
    metadata_dir,
    split_file,
    split_column,
    image_column,
    split="Train",
):
    assert split in [
        "Train",
        "Test",
    ], f"Split must be either Train or Test, but got {split}"

    print(f"Register neopolyp dataset, split: {split}")

    data_csv = read_csv(split_file)
    assert (
        split_column in data_csv.columns
    ), f"Split column {split_column} not found in {split_file}"
    assert (
        image_column in data_csv.columns
    ), f"Image column {image_column} not found in {split_file}"

    image_names = (
        data_csv[data_csv[split_column] == split][image_column]
        .values.reshape(-1)
        .tolist()
    )  # convert image names to list
    assert len(image_names) > 0, f"No images found in {split_file} for split {split}"

    DatasetCatalog.register(
        name,
        lambda: load_polyp_neod_semseg(
            image_dir, label_dir, metadata_dir, image_names, class_mapping
        ),
    )
    MetadataCatalog.get(name).set(
        image_dir=image_dir,
        label_dir=label_dir,
        split_file=split_file,
        split_column=split_column,
        image_column=image_column,
        class_mapping=class_mapping,
        evaluator_type="grounding_neopolyp",
        ignore_label=-1,
    )


def register_neopolyp_large_semseg(
    name,
    class_mapping,
    image_dir,
    label_dir,
    metadata_dir,
    split_file,
    split_key,
    image_key,
    label_key,
    unknown_file,
):

    print(f"Register {name} dataset, split: {split_key}")

    data_json = json.load(open(split_file, "r"))
    unknown_data = json.load(open(unknown_file, "r"))
    assert split_key in data_json, f"Split key {split_key} not found in {split_file}"

    split_data = data_json[split_key]
    assert len(split_data) > 0, f"No images found in {split_file} for split {split_key}"

    DatasetCatalog.register(
        name,
        lambda: load_neopolyp_large_semseg(
            image_dir,
            label_dir,
            metadata_dir,
            split_data,
            image_key,
            label_key,
            class_mapping,
            unknown_data,
        ),
    )
    MetadataCatalog.get(name).set(
        image_dir=image_dir,
        label_dir=label_dir,
        metadata_dir=metadata_dir,
        split_file=split_file,
        split_key=split_key,
        image_key=image_key,
        label_key=label_key,
        class_mapping=class_mapping,
        evaluator_type="grounding_neopolyp",
        ignore_label=-1,
    )


def register_all_polyp_neod_semseg(root):
    for prefix, data in _PREDEFINED_SPLITS_POLYP_NEOD_SEMSEG.items():
        (
            split,
            image_dir,
            label_dir,
            metadata_dir,
            split_file,
            split_column,
            image_column,
            class_mapping,
        ) = data.values()
        full_split = os.path.join(root, split_file)
        if not os.path.isfile(full_split):
            print(f"[register_polyp_neod_semseg] skip {prefix!r}: "
                  f"split file not found at {full_split}")
            continue
        register_polyp_neod_semseg(
            prefix,
            class_mapping,
            os.path.join(root, image_dir),
            os.path.join(root, label_dir),
            os.path.join(root, metadata_dir),
            full_split,
            split_column,
            image_column,
            split=split,
        )


def register_all_neopolyp_large_semseg(root):
    for prefix, data in _PREDEFINED_SPLITS_POLYP_NEOD_SEMSEG_LARGE.items():
        (
            split,
            image_dir,
            label_dir,
            metadata_dir,
            split_file,
            split_key,
            image_key,
            label_key,
            class_mapping,
            unknown_file,
        ) = data.values()
        #         name,
        # class_mapping,
        # image_dir,
        # label_dir,
        # split_file,
        # split_key,
        # image_key,
        # label_key,
        register_neopolyp_large_semseg(
            prefix,
            class_mapping,
            os.path.join(root, image_dir),
            os.path.join(root, label_dir),
            os.path.join(root, metadata_dir),
            os.path.join(root, split_file),
            split_key,
            image_key,
            label_key,
            os.path.join(root, unknown_file),
        )


_root = os.getenv("DATASET", "xdecoder_data")
register_all_polyp_neod_semseg(_root)
register_all_neopolyp_large_semseg(_root)
