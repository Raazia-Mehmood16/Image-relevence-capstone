"""
Generates the demo image corpus: 50 images across 5 categories (fox, wolf, dog,
bear, deer), each a simple generated PNG with a matching ground-truth sidecar
(<name>.meta.json) that the 'local' vision provider reads from.

Honest note (see BUILDLOG.md / README limitations): these are synthetic
placeholder images, not real photos, because this sandbox cannot reach
Unsplash/Pexels to download licensed photos. Swap this script's output for a
real Unsplash/Pexels corpus (licenses in Section 14 of the brief) before you
submit -- the whole pipeline downstream (schema validation, embeddings, guard,
eval) is unchanged either way; only VISION_PROVIDER needs to become gemini or
ollama to actually look at pixels instead of reading the seed metadata.
"""
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

SUBJECTS = ["fox", "wolf", "dog", "bear", "deer"]
COLORS = {
    "fox": (214, 96, 33),
    "wolf": (120, 120, 130),
    "dog": (181, 141, 90),
    "bear": (92, 64, 45),
    "deer": (163, 133, 96),
}
IMAGES_PER_SUBJECT = 10
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")


def make_image(subject: str, idx: int):
    w, h = 320, 240
    img = Image.new("RGB", (w, h), (235, 235, 230))
    draw = ImageDraw.Draw(img)
    color = COLORS[subject]
    rng = random.Random(f"{subject}-{idx}")

    # background "habitat" band
    draw.rectangle([0, h - 60, w, h], fill=(90, 140, 90))

    # body silhouette (ellipse) + head (circle) -- a crude but distinct shape per subject
    body_w = rng.randint(90, 130)
    body_h = rng.randint(50, 70)
    cx, cy = w // 2 + rng.randint(-20, 20), h // 2 + rng.randint(-10, 10)
    draw.ellipse([cx - body_w // 2, cy - body_h // 2, cx + body_w // 2, cy + body_h // 2], fill=color)
    head_r = rng.randint(24, 34)
    hx, hy = cx - body_w // 2 - head_r // 2, cy - body_h // 2
    draw.ellipse([hx - head_r, hy - head_r, hx + head_r, hy + head_r], fill=color)

    # ears/antlers as a cheap per-subject visual fingerprint
    if subject in ("fox", "wolf", "dog"):
        draw.polygon([(hx - head_r, hy - head_r), (hx - head_r - 10, hy - head_r - 20),
                      (hx - head_r + 8, hy - head_r - 5)], fill=color)
    elif subject == "deer":
        draw.line([(hx, hy - head_r), (hx - 15, hy - head_r - 30)], fill=(80, 60, 40), width=3)
        draw.line([(hx, hy - head_r), (hx + 10, hy - head_r - 28)], fill=(80, 60, 40), width=3)
    elif subject == "bear":
        draw.ellipse([hx - head_r - 6, hy - head_r - 6, hx - head_r + 8, hy - head_r + 8], fill=color)

    label = f"{subject}_{idx:02d}"
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((6, 4), label, fill=(30, 30, 30), font=font)

    filename = f"{label}.png"
    path = os.path.join(OUT_DIR, filename)
    img.save(path)

    meta = {"filename": filename, "true_subject": subject}
    with open(os.path.join(OUT_DIR, f"{label}.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return filename


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    made = []
    for subject in SUBJECTS:
        for i in range(1, IMAGES_PER_SUBJECT + 1):
            made.append(make_image(subject, i))
    print(f"Generated {len(made)} images across {len(SUBJECTS)} categories into {OUT_DIR}")


if __name__ == "__main__":
    main()
