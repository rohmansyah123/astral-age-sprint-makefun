"""Astral Age Sprint entrypoint (stdlib only).

Copies the entry's keyframe sheet (keyframes.jpg) to the output
directory as entry.png and prints its path.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(src):
        raise FileNotFoundError("keyframes.jpg missing next to main.py")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
