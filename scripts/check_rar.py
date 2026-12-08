"""Check FashionIQ RAR archive integrity and list contents."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rarfile

rar_path = Path("datasets/FashionIQ/fashionIQ_dataset.rar")
print(f"Archive: {rar_path} ({rar_path.stat().st_size / 1024**3:.2f} GB)")

rf = rarfile.RarFile(str(rar_path))
names = rf.namelist()
print(f"Valid: YES — {len(names)} entries")

# Show structure
dirs = set()
for n in names:
    parts = n.split("/")
    if len(parts) >= 2:
        dirs.add(parts[0])

print(f"Top-level dirs: {sorted(dirs)}")
print(f"\nFirst 20 entries:")
for n in names[:20]:
    info = rf.getinfo(n)
    size = info.file_size
    print(f"  {n:50s} {size:>10,d} bytes")

# Count by type
images = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]
captions = [n for n in names if n.lower().endswith(".json")]
others = [n for n in names if n not in images and n not in captions]
print(f"\nImages: {len(images)}")
print(f"Captions: {len(captions)}")
print(f"Other: {len(others)}")

# Total uncompressed size
total_bytes = sum(rf.getinfo(n).file_size for n in names)
print(f"Total uncompressed: {total_bytes / 1024**3:.2f} GB")

rf.close()
