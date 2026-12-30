"""Verify the immutable 0.3.0 artifacts against the staged release source."""
from pathlib import Path
import zipfile
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "waspnest_0.3.0"
DIST = ROOT / "release-artifacts" / "0.3.0"

def normalize(data):
    return data.replace(b"\r\n", b"\n")

def verify(path, data):
    assert (SOURCE / path).is_file(), path
    assert normalize((SOURCE / path).read_bytes()) == normalize(data), path

with zipfile.ZipFile(DIST / "waspnest-0.3.0-py3-none-any.whl") as archive:
    expected = {p.relative_to(SOURCE).as_posix() for p in (SOURCE / "waspnest").glob("*.py")}
    expected.add("waspnest/CHANGES.md")
    assert {p for p in archive.namelist() if p.startswith("waspnest/")} == expected
    for name in expected:
        verify(name, archive.read(name))
    assert b"\nVersion: 0.3.0\n" in normalize(archive.read("waspnest-0.3.0.dist-info/METADATA"))
with tarfile.open(DIST / "waspnest-0.3.0.tar.gz") as archive:
    for member in archive.getmembers():
        if not member.isfile():
            continue
        rel = member.name.split("/", 1)[1]
        if rel.startswith("waspnest.egg-info/") or rel in {"PKG-INFO", "setup.cfg"}:
            continue
        verify(rel, archive.extractfile(member).read())
print("0.3.0 package sources and frozen distributions agree.")
