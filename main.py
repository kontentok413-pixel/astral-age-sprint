import os
import shutil
import sys

# Gate cap for the handed-in sheet: 1 MiB, at most 1024x1024 px.
MAX_BYTES = 1_048_576


def fail(msg):
    print(f"main.py: {msg}", file=sys.stderr)
    raise SystemExit(1)


here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "keyframes.jpg")
if not os.path.isfile(src):
    fail(f"missing sheet: {src}")
size = os.path.getsize(src)
if size > MAX_BYTES:
    fail(f"sheet is {size} bytes, over the {MAX_BYTES} byte gate cap")
with open(src, "rb") as fh:
    head = fh.read(2)
    fh.seek(-2, os.SEEK_END)
    tail = fh.read(2)
if head != b"\xff\xd8" or tail != b"\xff\xd9":
    fail("sheet is not a readable JPEG (bad SOI/EOI markers)")

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
shutil.copyfile(src, out)
print(out)
