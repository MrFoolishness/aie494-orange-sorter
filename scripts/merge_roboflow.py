from pathlib import Path
import argparse
import hashlib
import os
import shutil
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "roboflow_sources.yaml"
RAW_DIR = Path(os.getenv("ROBOFLOW_DOWNLOAD_DIR", ROOT / "downloads" / "roboflow_raw"))
DATASET = ROOT / "dataset"
TARGET_NAMES = {0: "good_orange", 1: "spoiled_orange"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Merge Roboflow YOLO datasets into the project dataset.")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--reset", action="store_true", help="Clear current dataset images/labels before merging.")
    return parser.parse_args()


def clean_name(name):
    return name.lower().replace("_", " ").replace("-", " ").strip()


def short_source_code(name):
    return "".join(part[0] for part in name.split("_") if part)[:4] or "src"


def short_stem(source_name, split, image_path):
    digest = hashlib.sha1(str(image_path).encode("utf-8")).hexdigest()[:10]
    return f"{short_source_code(source_name)}_{split}_{digest}"


def infer_target_class(source_name):
    text = clean_name(source_name)
    if any(word in text for word in ["fresh", "good", "healthy", "normal", "ripe"]):
        if "rotten" not in text and "bad" not in text and "spoiled" not in text:
            return 0
    if any(word in text for word in ["rotten", "spoiled", "bad", "defect", "damaged", "mold"]):
        return 1
    return None


def build_class_map(source, source_names):
    explicit = {}
    aliases = source.get("class_aliases", {})
    for target_label, alias_list in aliases.items():
        target_id = 0 if target_label == "good_orange" else 1
        for alias in alias_list:
            explicit[clean_name(alias)] = target_id

    mapping = {}
    for source_id, name in source_names.items():
        normalized = clean_name(name)
        target = explicit.get(normalized)
        if target is None:
            target = infer_target_class(name)
        if target is not None:
            mapping[int(source_id)] = target
    return mapping


def read_names(data_yaml):
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def find_data_yaml(source_root):
    if not source_root.exists():
        raise FileNotFoundError(
            f"{source_root} does not exist. Run `python scripts/download_roboflow.py` first."
        )
    if not any(source_root.iterdir()):
        raise FileNotFoundError(
            f"{source_root} is empty. The Roboflow dataset has not been downloaded yet. "
            "Run `python scripts/download_roboflow.py` first and make sure it finishes successfully."
        )
    candidates = list(source_root.rglob("data.yaml"))
    if not candidates:
        raise FileNotFoundError(
            f"No data.yaml found under {source_root}. The download may have failed or used a different format."
        )
    return candidates[0]


def reset_dataset():
    for split in ["train", "val", "test"]:
        for kind in ["images", "labels"]:
            target = DATASET / kind / split
            target.mkdir(parents=True, exist_ok=True)
            for item in target.iterdir():
                if item.name == ".gitkeep":
                    continue
                if item.is_file():
                    item.unlink()


def write_project_data_yaml():
    data = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": TARGET_NAMES,
    }
    (DATASET / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def convert_label(src_label, dst_label, class_map):
    out_lines = []
    if not src_label.exists():
        return 0

    for line in src_label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            old_class = int(float(parts[0]))
        except ValueError:
            continue
        if old_class not in class_map:
            continue
        new_class = class_map[old_class]
        out_lines.append(" ".join([str(new_class)] + parts[1:5]))

    if out_lines:
        dst_label.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(out_lines)


def merge_source(source):
    source_root = RAW_DIR / source["name"]
    data_yaml = find_data_yaml(source_root)
    root = data_yaml.parent
    source_names = read_names(data_yaml)
    class_map = build_class_map(source, source_names)

    print(f"\nMerging {source['name']}")
    print(f"  source root: {root}")
    print(f"  source names: {source_names}")
    print(f"  class map: {class_map}")

    if not class_map:
        print("  skipped: no usable class mapping")
        return {"images": 0, "boxes": 0}

    counts = {"images": 0, "boxes": 0}
    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}

    for source_split, target_split in split_map.items():
        img_dir = root / source_split / "images"
        lbl_dir = root / source_split / "labels"
        if not img_dir.exists():
            img_dir = root / "images" / source_split
            lbl_dir = root / "labels" / source_split
        if not img_dir.exists():
            continue

        for image_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            safe_stem = short_stem(source["name"], source_split, image_path)
            dst_image = DATASET / "images" / target_split / f"{safe_stem}{image_path.suffix.lower()}"
            dst_label = DATASET / "labels" / target_split / f"{safe_stem}.txt"
            src_label = lbl_dir / f"{image_path.stem}.txt"

            boxes = convert_label(src_label, dst_label, class_map)
            if boxes == 0:
                continue
            shutil.copy2(image_path, dst_image)
            counts["images"] += 1
            counts["boxes"] += boxes

    print(f"  merged images: {counts['images']}")
    print(f"  merged boxes:  {counts['boxes']}")
    return counts


def write_attribution(config):
    lines = [
        "# Dataset Attribution",
        "",
        "The merged dataset was prepared from public Roboflow Universe datasets. Check each project page for license details before redistribution.",
        "",
    ]
    for source in config["sources"]:
        lines.extend([
            f"## {source['name']}",
            "",
            f"- URL: {source['source_url']}",
            f"- License: {source.get('license', 'see source page')}",
            f"- Roboflow workspace/project/version: `{source['workspace']}/{source['project']}/{source['version']}`",
            f"- Citation key: `{source.get('citation_key', source['name'])}`",
            "",
        ])
    (DATASET / "ATTRIBUTION.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    if args.reset:
        reset_dataset()

    total_images = 0
    total_boxes = 0
    for source in config["sources"]:
        try:
            counts = merge_source(source)
        except FileNotFoundError as exc:
            print(f"\nCannot merge {source['name']}:")
            print(f"  {exc}")
            print("\nFix:")
            print("  1. Set your Roboflow key:")
            print("     $env:ROBOFLOW_API_KEY=\"YOUR_KEY_HERE\"")
            print("  2. Download datasets:")
            print("     python scripts/download_roboflow.py")
            print("  3. Run merge again:")
            print("     python scripts/merge_roboflow.py --reset")
            raise SystemExit(1)
        total_images += counts["images"]
        total_boxes += counts["boxes"]

    write_project_data_yaml()
    write_attribution(config)

    print("\nMerged dataset summary")
    print(f"  images: {total_images}")
    print(f"  boxes:  {total_boxes}")
    print(f"  data:   {DATASET / 'data.yaml'}")
    print("\nNext run:")
    print("python scripts/check_dataset.py")


if __name__ == "__main__":
    main()
