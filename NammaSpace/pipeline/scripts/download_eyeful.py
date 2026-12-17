import argparse
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET_URL = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com"


def list_s3_jpgs(prefix: str, max_pages: int = 4) -> list[str]:
    keys: list[str] = []
    token = ""
    for _ in range(max_pages):
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        url = f"{BUCKET_URL}/?{urllib.parse.urlencode(q)}"
        with urllib.request.urlopen(url, timeout=30) as r:
            xml_bytes = r.read()
        root = ET.fromstring(xml_bytes)
        next_tok = ""
        for elem in root.iter():
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "Key" and elem.text and elem.text.lower().endswith(".jpg"):
                keys.append(elem.text)
            elif tag == "NextContinuationToken" and elem.text:
                next_tok = elem.text
        if not next_tok:
            break
        token = next_tok
    return keys


def download_one(args):
    key, out_path = args
    if out_path.exists() and out_path.stat().st_size > 1024:
        return True
    url = f"{BUCKET_URL}/{urllib.parse.quote(key)}"
    urllib.request.urlretrieve(url, str(out_path))
    return True



def list_available_scenes() -> list[str]:
    url = f"{BUCKET_URL}/?list-type=2&prefix=EyefulTower/&delimiter=/"
    with urllib.request.urlopen(url, timeout=30) as r:
        root = ET.fromstring(r.read())
    scenes = []
    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "CommonPrefixes":
            for child in elem:
                if child.tag.rsplit("}", 1)[-1] == "Prefix" and child.text:
                    name = child.text.strip("/").split("/")[-1]
                    if name:
                        scenes.append(name)
    return sorted(scenes)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="apartment")
    ap.add_argument("--res", default="images-jpeg-1k", choices=["images-jpeg-1k", "images-jpeg-2k"])
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--list-scenes", action="store_true")
    a = ap.parse_args()

    if a.list_scenes:
        print("[EYEFUL SCENES]", ", ".join(list_available_scenes()))
        return
    if not a.out:
        raise SystemExit("Provide --out <dir> or --list-scenes")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer eye-level pinhole cameras (18-21) on Eyeful Tower v2 apartment rig
    all_keys: list[str] = []
    for cam in ["18", "19", "20", "21"]:
        found = list_s3_jpgs(f"EyefulTower/{a.scene}/{a.res}/{cam}/", max_pages=2)
        all_keys.extend(found)

    if len(all_keys) < a.count:
        all_keys = list_s3_jpgs(f"EyefulTower/{a.scene}/{a.res}/", max_pages=5)

    if not all_keys:
        raise RuntimeError(f"No JPEGs found under EyefulTower/{a.scene}/{a.res}/")

    # Sort by capture shot ID (DSCxxxx) so trajectory order is chronological
    def sort_key(k: str):
        name = Path(k).stem
        parts = name.split("_", 1)
        return (parts[1] if len(parts) > 1 else name, parts[0])

    all_keys.sort(key=sort_key)
    step = max(1, len(all_keys) // a.count)
    selected = all_keys[::step][:a.count]
    print(f"[EYEFUL] Found {len(all_keys)} JPEGs -> downloading {len(selected)} evenly spaced views ({a.res})...")

    tasks = []
    for idx, k in enumerate(selected):
        stem = Path(k).stem
        parts = stem.split("_", 1)
        fname = f"{idx:04d}_{parts[1]}_{parts[0]}.jpg" if len(parts) > 1 else f"{idx:04d}_{stem}.jpg"
        tasks.append((k, out_dir / fname))

    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(download_one, tasks))

    print(f"[OK] Downloaded {len(tasks)} crisp Eyeful Tower images -> {out_dir}")


if __name__ == "__main__":
    main()