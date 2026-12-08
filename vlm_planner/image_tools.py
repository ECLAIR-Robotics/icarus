import hashlib
import os

from PIL import Image

CACHE_DIR = ".cache"


def _cached_path(source: str, tag: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    digest = hashlib.md5(f"{os.path.abspath(source)}{tag}".encode()).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{digest}.png")


def upscale(path: str, min_width: int = 1600) -> str:
    image = Image.open(path).convert("RGB")
    if image.width >= min_width:
        return path
    factor = min_width / image.width
    out = _cached_path(path, f"up{min_width}")
    image.resize((round(image.width * factor), round(image.height * factor)), Image.LANCZOS).save(out)
    return out


def crop_region(path: str, box: tuple[float, float, float, float], min_width: int = 1400) -> str:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    region = image.crop((round(box[0] * width), round(box[1] * height), round(box[2] * width), round(box[3] * height)))
    factor = max(1.0, min_width / region.width)
    out = _cached_path(path, f"crop{box}{min_width}")
    region.resize((round(region.width * factor), round(region.height * factor)), Image.LANCZOS).save(out)
    return out
