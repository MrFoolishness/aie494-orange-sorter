from pathlib import Path
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
DATA_YAML = DATASET / "data.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_classes():
    with DATA_YAML.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def check_split(split, classes):
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    missing_labels = []
    empty_labels = []
    bad_rows = []
    class_counts = {class_id: 0 for class_id in classes}

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(image_path.name)
            continue

        rows = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            empty_labels.append(label_path.name)
            continue

        try:
            with Image.open(image_path) as im:
                width, height = im.size
            if width <= 0 or height <= 0:
                bad_rows.append((label_path.name, "image has invalid dimensions"))
        except Exception as exc:
            bad_rows.append((label_path.name, f"image cannot be opened: {exc}"))

        for row_number, row in enumerate(rows, start=1):
            parts = row.split()
            if len(parts) != 5:
                bad_rows.append((label_path.name, f"row {row_number}: expected 5 values"))
                continue
            try:
                class_id = int(parts[0])
                box = [float(v) for v in parts[1:]]
            except ValueError:
                bad_rows.append((label_path.name, f"row {row_number}: non-numeric value"))
                continue
            if class_id not in classes:
                bad_rows.append((label_path.name, f"row {row_number}: unknown class {class_id}"))
            else:
                class_counts[class_id] += 1
            if any(v < 0 or v > 1 for v in box):
                bad_rows.append((label_path.name, f"row {row_number}: box values must be 0..1"))
            if box[2] <= 0 or box[3] <= 0:
                bad_rows.append((label_path.name, f"row {row_number}: width/height must be positive"))

    return {
        "split": split,
        "images": len(images),
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "bad_rows": bad_rows,
        "class_counts": class_counts,
    }


def main():
    classes = load_classes()
    print("Classes:")
    for class_id, name in classes.items():
        print(f"  {class_id}: {name}")

    all_ok = True
    for split in ["train", "val", "test"]:
        result = check_split(split, classes)
        print(f"\n{split.upper()}")
        print(f"  images: {result['images']}")
        for class_id, count in result["class_counts"].items():
            print(f"  boxes {classes[class_id]}: {count}")

        if result["missing_labels"]:
            all_ok = False
            print("  missing labels:")
            for item in result["missing_labels"][:20]:
                print(f"    - {item}")
        if result["empty_labels"]:
            all_ok = False
            print("  empty labels:")
            for item in result["empty_labels"][:20]:
                print(f"    - {item}")
        if result["bad_rows"]:
            all_ok = False
            print("  label problems:")
            for filename, problem in result["bad_rows"][:20]:
                print(f"    - {filename}: {problem}")

    if all_ok:
        print("\nDataset check passed.")
    else:
        print("\nDataset check found problems. Fix them before training.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

