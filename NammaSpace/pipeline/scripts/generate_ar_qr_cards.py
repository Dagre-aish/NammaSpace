import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
import qrcode
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent


def generate_cards(room: str, base_url: str):
    work = ROOT / "pipeline" / "work" / room
    venue_dir = ROOT / "viewer" / "public" / "venues" / room
    out_dir = work / "ar_qr_cards"
    out_dir.mkdir(parents=True, exist_ok=True)

    pois_path = venue_dir / "pois.json"
    pois = json.loads(pois_path.read_text(encoding="utf-8-sig")) if pois_path.exists() else []
    targets = pois[:4] if pois else [{"id": "entrance", "name": "Main Entrance"}]

    for poi in targets:
        qs = urlencode({"venue": room, "from": poi["id"], "ar": "1", "sync": "1"})
        url = f"{base_url.rstrip('/')}/?{qs}"
        qr = qrcode.make(url).convert("RGB").resize((480, 480))
        card = Image.new("RGB", (600, 720), (15, 20, 28))
        card.paste(qr, (60, 120))
        draw = ImageDraw.Draw(card)
        draw.text((60, 40), f"NAMMA SPACE  |  {room.upper()}", fill=(34, 211, 238))
        draw.text((60, 76), f"AR ANCHOR: {poi['name']}", fill=(241, 245, 249))
        draw.text((60, 628), "Scan on mobile Chrome to re-sync AR heading", fill=(148, 163, 184))
        card.save(out_dir / f"qr_{poi['id']}.png")

    print(f"[OK] Generated {len(targets)} printable AR QR cards -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("room")
    ap.add_argument("--base-url", default="http://localhost:5173")
    a = ap.parse_args()
    generate_cards(a.room, a.base_url)