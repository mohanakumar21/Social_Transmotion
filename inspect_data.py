import json
import os
import sys
import zipfile

path = sys.argv[1]
MAX_DEPTH = 6


def show(name, meta):
    comp = meta.get("compressor")
    comp_id = comp.get("id") if isinstance(comp, dict) else comp
    print("  ", name, "|", meta["shape"], "|", meta["chunks"], "|", meta["dtype"], "|", comp_id)


def walk(folder, rel, depth):
    zarray = os.path.join(folder, ".zarray")
    if os.path.exists(zarray):
        with open(zarray) as f:
            show(rel or ".", json.load(f))
        return  # do not list the thousands of chunk files inside an array
    if depth >= MAX_DEPTH:
        return
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        if entry.is_dir():
            walk(entry.path, (rel + "/" if rel else "") + entry.name, depth + 1)


if os.path.isdir(path):
    print("folder:", path)
    print("top-level entries (first 30):")
    for e in sorted(os.scandir(path), key=lambda e: e.name)[:30]:
        print("  ", "[dir] " if e.is_dir() else "[file]", e.name)
    print()
    print("arrays found (path | shape | chunks | dtype | compressor):")
    walk(path, "", 0)
elif zipfile.is_zipfile(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        print("zip file with", len(names), "entries; first entries:")
        for n in names[:10]:
            print("  ", n)
        print()
        print("arrays found (path | shape | chunks | dtype | compressor):")
        for n in names:
            if n.endswith(".zarray"):
                show(n[:-len("/.zarray")], json.loads(z.read(n)))
else:
    print("This is neither a folder nor a zip file:", path)