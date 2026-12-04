"""Extract the actual plotted pixels, not captions or page furniture, from the reference PDF."""
import argparse
import hashlib
from pathlib import Path

PAPER = "1c9c049ca45ec407f7d1a8fded9469ba6605a79df7e26a5e595edb49fd2d6a34"
# (one-based PDF page, image XObject, paper figure/panel)
PANELS = [(11,2,"01"), (11,3,"02a"), (11,4,"02b"), (11,5,"02c"),
          (12,6,"03a"), (12,7,"03b"), (12,8,"04"), (13,9,"05"),
          (27,10,"06"), (29,11,"07"), (29,12,"08"), (30,13,"09"), (31,14,"10")]


def main():
    from pypdf import PdfReader
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("new_directory", type=Path)
    a = p.parse_args()
    if hashlib.sha256(a.pdf.read_bytes()).hexdigest() != PAPER:
        p.error("not the manuscript version associated with this panel map")
    reader = PdfReader(a.pdf)
    a.new_directory.mkdir(parents=True, exist_ok=False)
    for page, obj, panel in PANELS:
        pixels = reader.pages[page-1].images[f"/Im{obj}"].image.convert("RGB")
        pixels.save(a.new_directory/f"figure_{panel}.png")


if __name__ == "__main__":
    main()
