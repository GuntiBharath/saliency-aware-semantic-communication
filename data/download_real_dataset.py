"""
Real Open-Source Dataset Downloader.
Downloads authentic open-source benchmark images from:
1. PASCAL VOC / Darknet / COCO Object-Centric Benchmark Images (pjreddie/darknet & ultralytics)
   - VOC classes: aeroplane/aviation, bird/eagle, dog, horse, person, bus, giraffe, kite
2. Kodak Lossless True Color Image Suite (Standard IEEE Image Compression Benchmark)
   - Images 01 to 24 from Kodak PCD0992 repository
3. OpenCV Benchmark Test Images (baboon, butterfly, fruits)
"""

import os
import ssl
import urllib.request
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DATA_DIR = os.path.join(BASE_DIR, "data", "real_dataset")
os.makedirs(REAL_DATA_DIR, exist_ok=True)

# List of authentic open-source dataset images with direct raw URLs
REAL_DATASET_URLS = [
    # --- PASCAL VOC & COCO Object-Centric Benchmarks ---
    ("voc_dog.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg"),
    ("voc_eagle_bird.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/eagle.jpg"),
    ("voc_horses.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/horses.jpg"),
    ("voc_person.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/person.jpg"),
    ("voc_giraffe.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/giraffe.jpg"),
    ("voc_kite.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/kite.jpg"),
    ("voc_scream.jpg", "https://raw.githubusercontent.com/pjreddie/darknet/master/data/scream.jpg"),
    ("voc_bus.jpg", "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg"),
    ("voc_athletes.jpg", "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg"),
    ("coco_val_sample.jpg", "https://raw.githubusercontent.com/open-mmlab/mmpose/master/tests/data/coco/000000000785.jpg"),
    ("voc_airplane_travel.jpg", "https://raw.githubusercontent.com/svas-annotator/bounding_box_project/main/sample_images/pexels-sebcomantravel-3590443.jpg"),

    # --- OpenCV Standard Vision Benchmarks ---
    ("opencv_baboon.jpg", "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/baboon.jpg"),
    ("opencv_butterfly.jpg", "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/butterfly.jpg"),
    ("opencv_fruits.jpg", "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg"),
    ("opencv_rubberwhale.png", "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/rubberwhale1.png"),

    # --- Kodak Lossless True Color Image Suite (Standard IEEE Compression Benchmark) ---
    ("kodak_01.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/01.png"),
    ("kodak_02.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/02.png"),
    ("kodak_03.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/03.png"),
    ("kodak_04.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/04.png"),
    ("kodak_05.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/05.png"),
    ("kodak_07.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/07.png"),
    ("kodak_08.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/08.png"),
    ("kodak_12.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/12.png"),
    ("kodak_15.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/15.png"),
    ("kodak_20.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/20.png"),
    ("kodak_23.png", "https://raw.githubusercontent.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/master/PhotoCD_PCD0992/23.png")
]


def download_real_dataset(target_dir: str = REAL_DATA_DIR, resize_to_256: bool = True):
    print("=" * 70)
    print("Downloading Real Open-Source Benchmark Dataset (VOC, COCO, Kodak, OpenCV)")
    print(f"Destination: {target_dir}")
    print("=" * 70)

    ctx = ssl._create_unverified_context()
    downloaded_files = []

    for filename, url in REAL_DATASET_URLS:
        filepath = os.path.join(target_dir, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
            print(f"✓ Already present: {filename}")
            downloaded_files.append(filepath)
            continue

        try:
            print(f"Downloading {filename} from {url[:55]}...", end=" ", flush=True)
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, context=ctx, timeout=12) as resp:
                data = resp.read()
                with open(filepath, "wb") as f:
                    f.write(data)

            # Optionally verify and normalize image
            if resize_to_256:
                with Image.open(filepath) as img:
                    img_rgb = img.convert("RGB")
                    img_resized = img_rgb.resize((256, 256), Image.Resampling.LANCZOS)
                    img_resized.save(filepath, "PNG")

            print(f"DONE ({len(data)} bytes -> 256x256 PNG)")
            downloaded_files.append(filepath)
        except Exception as e:
            print(f"FAILED ({e})")

    print(f"\nSuccessfully downloaded and prepared {len(downloaded_files)} real open-source images in {target_dir}")
    return downloaded_files


if __name__ == "__main__":
    download_real_dataset()
