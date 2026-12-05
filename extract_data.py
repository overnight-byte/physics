import os
import sys
import zipfile
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(PROJECT_DIR, "data", "experiment_1")


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_data.py <path_to_experiment_1.zip>")
        sys.exit(1)

    zip_path = sys.argv[1]
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    os.makedirs(DEFAULT_OUT_DIR, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DEFAULT_OUT_DIR)
    print(f"Extracted archive to: {DEFAULT_OUT_DIR}")

    for root, _, files in os.walk(DEFAULT_OUT_DIR):
        imgs = sorted([f for f in files if f.lower().endswith((".bmp", ".png", ".jpg", ".tif"))])
        if imgs:
            im = Image.open(os.path.join(root, imgs[0]))
            print(f"Found {len(imgs)} images in {root} | Mode={im.mode}, Size={im.size}")


if __name__ == "__main__":
    main()
