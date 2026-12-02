"""Strip directory entries from the pptx zip (they break some cloud viewers)."""
import shutil
import sys
import zipfile
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "seeing_through_the_shake.pptx")
tmp = src.with_suffix(".tmp")
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        if not item.filename.endswith("/"):
            zout.writestr(item, zin.read(item.filename))
shutil.move(tmp, src)
print("cleaned", src.name)
