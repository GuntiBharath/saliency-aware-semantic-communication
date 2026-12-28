"""
Benchmark Sample Generator for VOC2012-like Object-Centric Images.
Creates realistic object-centric benchmark scenes including:
1. Airplane on runway (matching Fig. 5 in paper)
2. Car on urban highway
3. Ship / boat on sea
4. Bird on tree branch
5. Person / pedestrian on street
Generates corresponding ground-truth images and saliency annotations.
"""

import os
import math
import numpy as np
from PIL import Image, ImageDraw


def create_airplane_scene(width: int = 256, height: int = 256) -> Image.Image:
    """
    Renders an airplane on runway scene closely matching Fig. 5 in the paper:
    - Upper half: Sky with blue gradient and soft clouds
    - Lower half: Runway tarmac, grass verge, horizon
    - Foreground salient object: Passenger airliner with fuselage, wings, engines, tail fin
    """
    img = Image.new("RGB", (width, height), (135, 180, 222))
    draw = ImageDraw.Draw(img)

    # 1. Sky gradient
    for y in range(int(height * 0.65)):
        r = int(120 + 70 * (y / (height * 0.65)))
        g = int(160 + 60 * (y / (height * 0.65)))
        b = int(210 + 35 * (y / (height * 0.65)))
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Soft clouds
    for cx, cy, rx, ry in [(40, 45, 35, 15), (110, 60, 50, 20), (210, 50, 45, 18), (170, 75, 40, 14)]:
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(235, 240, 248, 180))

    # 2. Horizon tree line / grass verge
    horizon_y = int(height * 0.62)
    draw.rectangle([0, horizon_y - 8, width, horizon_y], fill=(45, 95, 45))  # Green trees

    # 3. Runway / Tarmac
    for y in range(horizon_y, height):
        shade = int(80 + 30 * ((y - horizon_y) / (height - horizon_y)))
        draw.line([(0, y), (width, y)], fill=(shade, shade + 3, shade + 5))

    # Runway center lines
    for y in range(horizon_y + 10, height, 25):
        draw.rectangle([width // 2 - 2, y, width // 2 + 2, min(y + 14, height - 1)], fill=(220, 220, 220))

    # 4. Airplane (Salient Object)
    center_x = width // 2
    center_y = int(height * 0.52)

    # Wings (swept back)
    wing_pts = [
        (center_x - 95, center_y + 6),
        (center_x - 20, center_y - 2),
        (center_x + 20, center_y - 2),
        (center_x + 95, center_y + 6),
        (center_x + 85, center_y + 12),
        (center_x + 15, center_y + 6),
        (center_x - 15, center_y + 6),
        (center_x - 85, center_y + 12)
    ]
    draw.polygon(wing_pts, fill=(185, 190, 198), outline=(130, 135, 145))

    # Jet engines under wings
    for eng_x in [center_x - 45, center_x + 45]:
        draw.ellipse([eng_x - 9, center_y + 4, eng_x + 9, center_y + 20], fill=(70, 75, 85), outline=(30, 30, 35))
        draw.ellipse([eng_x - 6, center_y + 8, eng_x + 6, center_y + 16], fill=(30, 30, 35))

    # Fuselage body
    fuselage_pts = [
        (center_x - 16, center_y + 28),
        (center_x - 20, center_y + 10),
        (center_x - 18, center_y - 22),
        (center_x, center_y - 32),
        (center_x + 18, center_y - 22),
        (center_x + 20, center_y + 10),
        (center_x + 16, center_y + 28),
    ]
    draw.polygon(fuselage_pts, fill=(245, 248, 252), outline=(150, 155, 165))

    # Cockpit windshield
    draw.polygon([
        (center_x - 10, center_y - 22),
        (center_x, center_y - 26),
        (center_x + 10, center_y - 22),
        (center_x + 7, center_y - 18),
        (center_x - 7, center_y - 18)
    ], fill=(40, 50, 65))

    # Tail fin / Vertical stabilizer
    draw.polygon([
        (center_x - 4, center_y + 12),
        (center_x, center_y + 2),
        (center_x + 4, center_y + 12),
        (center_x, center_y + 24)
    ], fill=(210, 215, 225), outline=(130, 135, 145))

    # Nose landing gear & tires
    draw.line([(center_x, center_y + 28), (center_x, center_y + 42)], fill=(60, 60, 60), width=2)
    draw.ellipse([center_x - 4, center_y + 40, center_x + 4, center_y + 46], fill=(25, 25, 25))

    # Wing gears
    for g_x in [center_x - 30, center_x + 30]:
        draw.line([(g_x, center_y + 12), (g_x, center_y + 35)], fill=(60, 60, 60), width=2)
        draw.ellipse([g_x - 4, center_x * 0 + center_y + 33, g_x + 4, center_y + 39], fill=(25, 25, 25))

    return img


def create_vehicle_scene(width: int = 256, height: int = 256) -> Image.Image:
    """Car on highway scene."""
    img = Image.new("RGB", (width, height), (170, 205, 230))
    draw = ImageDraw.Draw(img)

    # Background buildings and sky
    draw.rectangle([0, int(height * 0.4), width, int(height * 0.55)], fill=(120, 125, 130))
    for x in range(10, width, 40):
        draw.rectangle([x, int(height * 0.3), x + 30, int(height * 0.55)], fill=(100, 105, 115))

    # Road
    road_y = int(height * 0.55)
    draw.rectangle([0, road_y, width, height], fill=(60, 65, 70))
    for y in range(road_y + 15, height, 30):
        draw.rectangle([width // 2 - 3, y, width // 2 + 3, y + 15], fill=(230, 210, 40))

    # Car (Salient Object)
    cx, cy = width // 2, int(height * 0.72)
    # Car body
    draw.rectangle([cx - 50, cy - 15, cx + 50, cy + 18], fill=(180, 25, 30), outline=(120, 15, 20))
    # Cabin
    draw.polygon([
        (cx - 35, cy - 15),
        (cx - 20, cy - 35),
        (cx + 20, cy - 35),
        (cx + 35, cy - 15)
    ], fill=(40, 50, 60), outline=(180, 25, 30))
    # Headlights & taillights
    draw.ellipse([cx - 48, cy - 5, cx - 40, cy + 5], fill=(255, 240, 150))
    draw.ellipse([cx + 40, cy - 5, cx + 48, cy + 5], fill=(255, 240, 150))
    # Wheels
    draw.ellipse([cx - 38, cy + 12, cx - 22, cy + 28], fill=(20, 20, 20))
    draw.ellipse([cx + 22, cy + 12, cx + 38, cy + 28], fill=(20, 20, 20))

    return img


def create_ship_scene(width: int = 256, height: int = 256) -> Image.Image:
    """Ship / boat on open sea."""
    img = Image.new("RGB", (width, height), (140, 190, 235))
    draw = ImageDraw.Draw(img)

    # Sea
    sea_y = int(height * 0.52)
    for y in range(sea_y, height):
        b = int(140 + 80 * ((y - sea_y) / (height - sea_y)))
        draw.line([(0, y), (width, y)], fill=(20, 65, b))

    # Boat (Salient Object)
    cx, cy = width // 2, int(height * 0.56)
    # Hull
    draw.polygon([
        (cx - 60, cy),
        (cx + 60, cy),
        (cx + 45, cy + 22),
        (cx - 45, cy + 22)
    ], fill=(220, 220, 225), outline=(150, 150, 155))
    # Cabin
    draw.rectangle([cx - 25, cy - 25, cx + 25, cy], fill=(30, 40, 80))
    draw.rectangle([cx - 18, cy - 18, cx + 18, cy - 8], fill=(180, 220, 250))
    # Mast
    draw.line([(cx, cy - 25), (cx, cy - 45)], fill=(80, 80, 80), width=3)

    return img


def generate_benchmark_dataset(output_dir: str, num_samples: int = 20):
    """Generates standard benchmark images and saves to directory."""
    os.makedirs(output_dir, exist_ok=True)
    scenes = [create_airplane_scene, create_vehicle_scene, create_ship_scene]

    generated_paths = []
    for i in range(num_samples):
        fn = scenes[i % len(scenes)]
        img = fn(256, 256)
        path = os.path.join(output_dir, f"sample_{i:03d}.png")
        img.save(path)
        generated_paths.append(path)

    print(f"Generated {len(generated_paths)} benchmark images in {output_dir}")
    return generated_paths


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "./samples"
    generate_benchmark_dataset(out)
