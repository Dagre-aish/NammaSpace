import argparse, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TYPES = {".rad": "application/octet-stream", ".sog": "application/octet-stream", ".glb": "model/gltf-binary", ".json": "application/json", ".png": "image/png"}
ap = argparse.ArgumentParser(); ap.add_argument("room"); ap.add_argument("--configure-cors", action="store_true")
a = ap.parse_args()
import boto3
client = boto3.client("s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
bucket = os.environ["R2_BUCKET"]
if a.configure_cors:
    client.put_bucket_cors(Bucket=bucket, CORSConfiguration={"CORSRules": [{"AllowedOrigins": ["*"], "AllowedMethods": ["GET", "HEAD"], "AllowedHeaders": ["Range", "Origin"], "ExposeHeaders": ["Content-Length", "Content-Range", "Accept-Ranges"], "MaxAgeSeconds": 86400}]})
vdir = ROOT / "viewer" / "public" / "venues" / a.room
for p in sorted(vdir.rglob("*")):
    if p.is_file():
        rel = p.relative_to(ROOT / "viewer" / "public").as_posix()
        cc = "public, max-age=31536000, immutable" if p.suffix in {".rad", ".sog", ".glb"} else "public, max-age=60"
        client.upload_file(str(p), bucket, rel, ExtraArgs={"ContentType": TYPES.get(p.suffix, "application/octet-stream"), "CacheControl": cc})
print(f"[OK] Uploaded {a.room} to R2 bucket '{bucket}'")