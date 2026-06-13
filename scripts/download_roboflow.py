from pathlib import Path
import argparse
import os
import shutil
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "roboflow_sources.yaml"
RAW_DIR = Path(os.getenv("ROBOFLOW_DOWNLOAD_DIR", ROOT / "downloads" / "roboflow_raw"))


def parse_args():
    parser = argparse.ArgumentParser(description="Download selected Roboflow Universe datasets.")
    parser.add_argument("--api-key", default=None, help="Roboflow API key. Prefer setting ROBOFLOW_API_KEY.")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--only", nargs="*", default=None, help="Optional source name(s) to download.")
    parser.add_argument("--force", action="store_true", help="Remove existing downloaded folders and download again.")
    return parser.parse_args()


def main():
    args = parse_args()
    api_key = args.api_key or os.getenv("ROBOFLOW_API_KEY") or os.getenv("RF_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing Roboflow API key. Set it in PowerShell:\n"
            "$env:ROBOFLOW_API_KEY='YOUR_KEY_HERE'\n"
            "Then run this script again."
        )

    from roboflow import Roboflow

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    selected = set(args.only or [])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)

    for source in config["sources"]:
        if selected and source["name"] not in selected:
            continue

        target = RAW_DIR / source["name"]
        has_data_yaml = target.exists() and any(target.rglob("data.yaml"))
        if target.exists() and (args.force or not has_data_yaml):
            print(f"  removing incomplete/existing folder: {target}")
            shutil.rmtree(target)

        print(f"\nDownloading {source['name']}")
        print(f"  workspace: {source['workspace']}")
        print(f"  project:   {source['project']}")
        print(f"  version:   {source['version']}")
        print(f"  format:    {source.get('format', 'yolov8')}")

        project = rf.workspace(source["workspace"]).project(source["project"])
        dataset = project.version(source["version"]).download(
            source.get("format", "yolov8"),
            location=str(target),
        )
        print(f"  saved to:  {getattr(dataset, 'location', target)}")
        if not target.exists() or not any(target.rglob("data.yaml")):
            print("  warning: download returned but no data.yaml was found in the target folder.")

    print("\nDownload complete. Next run:")
    print("python scripts/merge_roboflow.py --reset")


if __name__ == "__main__":
    main()
