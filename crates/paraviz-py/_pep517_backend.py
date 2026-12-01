"""PEP 517 build backend wrapping maturin.

maturin only packages the ``paraviz`` package from ``python-source``; the
top-level ``paraview`` / ``vtk`` / ``vtkmodules`` shim packages are added to
the wheel here so that ``import paraview.simple`` works after
``pip install paraviz``. The same patching makes sdist-built wheels correct:
maturin's generated sdist keeps the whole repo under ``crates/paraviz-py/``,
so the shim lookup checks both layouts.
"""

import base64
import csv
import glob
import hashlib
import io
import os
import tarfile
import zipfile

import maturin

_HERE = os.path.dirname(os.path.abspath(__file__))

SHIM_PACKAGES = ("paraview", "vtk", "vtkmodules")


def _python_roots():
    # In-repo build: <crate>/python. Maturin sdist build: <sdist>/crates/paraviz-py/python.
    return [
        os.path.join(_HERE, "python"),
        os.path.join(_HERE, "crates", "paraviz-py", "python"),
    ]


def _shim_files():
    out = {}
    for root in _python_roots():
        if not os.path.isdir(root):
            continue
        for pkg in SHIM_PACKAGES:
            for path in glob.glob(os.path.join(root, pkg, "**", "*"), recursive=True):
                if not os.path.isfile(path):
                    continue
                if "__pycache__" in path or path.endswith(".pyc"):
                    continue
                out[os.path.relpath(path, root)] = path
    return out


def _patch_wheel(wheel_path):
    shims = _shim_files()
    if not shims:
        raise RuntimeError("no shim packages found under python/")
    tmp = wheel_path + ".tmp"
    with zipfile.ZipFile(wheel_path) as zin:
        existing = set(zin.namelist())
        missing = {arc: src for arc, src in shims.items() if arc not in existing}
        if not missing:
            return
        record_path, = (name for name in existing if name.endswith(".dist-info/RECORD"))
        record = io.StringIO(newline="")
        records = csv.writer(record, lineterminator="\n")
        for row in csv.reader(io.StringIO(zin.read(record_path).decode("utf-8"))):
            if row[0] != record_path:
                records.writerow(row)

        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename != record_path:
                    zout.writestr(item, zin.read(item.filename))
            for arc, src in sorted(missing.items()):
                with open(src, "rb") as file:
                    payload = file.read()
                digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode("ascii").rstrip("=")
                zout.writestr(arc, payload)
                records.writerow((arc, f"sha256={digest}", len(payload)))
            records.writerow((record_path, "", ""))
            zout.writestr(record_path, record.getvalue().encode("utf-8"))
    os.replace(tmp, wheel_path)


def _patch_sdist(sdist_path):
    # Make the backend importable from the sdist root (backend-path = ["."]).
    backend_src = os.path.join(_HERE, "_pep517_backend.py")
    tmp = sdist_path + ".tmp"
    with tarfile.open(sdist_path) as tin, tarfile.open(tmp, "w:gz") as tout:
        names = tin.getnames()
        root = names[0].split("/")[0] if names else ""
        for member in tin.getmembers():
            data = tin.extractfile(member).read() if member.isfile() else None
            if member.isfile() and member.name == f"{root}/pyproject.toml":
                text = data.decode("utf-8")
                # Ensure the generated pyproject keeps our wrapper backend at ["."].
                text = text.replace('build-backend = "maturin"', 'build-backend = "_pep517_backend"')
                if "backend-path" not in text:
                    text = text.replace(
                        'build-backend = "_pep517_backend"',
                        'build-backend = "_pep517_backend"\nbackend-path = ["."]',
                    )
                data = text.encode("utf-8")
            tout.addfile(member, io.BytesIO(data) if data is not None else None)
        info = tarfile.TarInfo(f"{root}/_pep517_backend.py")
        with open(backend_src, "rb") as fh:
            payload = fh.read()
        info.size = len(payload)
        info.mtime = 0
        tout.addfile(info, io.BytesIO(payload))
    os.replace(tmp, sdist_path)


def _resolve(directory, name):
    return name if os.path.isabs(name) else os.path.join(directory, name)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = maturin.build_wheel(wheel_directory, config_settings, metadata_directory)
    _patch_wheel(_resolve(wheel_directory, name))
    return name


def build_sdist(sdist_directory, config_settings=None):
    name = maturin.build_sdist(sdist_directory, config_settings)
    _patch_sdist(_resolve(sdist_directory, name))
    return name


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    name = maturin.build_editable(wheel_directory, config_settings, metadata_directory)
    _patch_wheel(_resolve(wheel_directory, name))
    return name


def get_requires_for_build_wheel(config_settings=None):
    return maturin.get_requires_for_build_wheel(config_settings)


def get_requires_for_build_sdist(config_settings=None):
    return maturin.get_requires_for_build_sdist(config_settings)


def get_requires_for_build_editable(config_settings=None):
    return maturin.get_requires_for_build_editable(config_settings)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    return maturin.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return maturin.prepare_metadata_for_build_editable(metadata_directory, config_settings)
