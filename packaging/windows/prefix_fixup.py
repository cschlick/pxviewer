"""Rewrite the build-time env prefix to the installed location.

Conda embeds the env's creation path in config files — qt*.conf, Jupyter
kernelspecs, .pth files, dist-info records, conda-meta. The env was created in
CI at BUILD_PREFIX; the installer drops it wherever the user chose. This runs
once post-install and rewrites every file containing the prefix, in either
slash direction.

Only files that decode as UTF-8 are rewritten. Binary files that embed the
prefix (Scripts\\*.exe shims) are skipped: rewriting a byte string to a
different length would corrupt them, and nothing in the app launches them —
the shortcut calls pythonw.exe directly.

    prefix_fixup.py <old prefix> <env dir> [--write-list]

The env holds ~300k files (5+ GB) and only a few hundred contain the prefix, so
the build runs this once with --write-list against the staged env: it records
those files in LIST_NAME and rewrites nothing. At install time, with the list
present, only the listed files are read; without it, every file is scanned.
"""

import argparse
import os
import stat
import sys
import tempfile

LIST_NAME = ".pxviewer-prefix-files"


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _env_dir(value):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"env dir must be a directory path, got {value!r}")
    try:
        path = os.fspath(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"env dir must be a directory path, got {value!r}") from exc
    if not isinstance(path, str) or not os.path.isdir(path):
        raise ValueError(f"env dir is not a directory: {value!r}")
    return path


def _old_prefix(value):
    value = _text(value, "old prefix")
    stripped = value.strip("/\\")
    if len(stripped) < 2 or (len(stripped) == 2 and stripped[1] == ":") or \
            ("/" not in value and "\\" not in value):
        raise ValueError(f"old prefix must be a path, got {value!r}")
    drive, tail = os.path.splitdrive(value)
    if drive and not tail.strip("/\\"):
        raise ValueError(f"old prefix must not be a filesystem root: {value!r}")
    return value


def _needles(value):
    if isinstance(value, (bytes, bytearray, str)) or value is None:
        raise ValueError("prefix needles must be a sequence of non-empty bytes")
    try:
        needles = list(value)
    except TypeError as exc:
        raise ValueError(
            "prefix needles must be a sequence of non-empty bytes") from exc
    if not needles:
        raise ValueError("prefix needles must not be empty")
    for i, needle in enumerate(needles):
        if not isinstance(needle, (bytes, bytearray)) or not needle:
            raise ValueError(f"prefix needle {i} must be non-empty bytes")
    return [bytes(n) for n in needles]


def _listed_path(env_dir, value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"prefix list entry must be a relative path: {value!r}")
    path = os.path.normpath(value)
    if os.path.isabs(path) or path.startswith(("\\\\", "/")) or \
            (len(path) > 2 and path[1] == ":" and path[2] in "/\\") or \
            path == os.pardir or path.startswith(os.pardir + os.sep):
        raise ValueError(f"prefix list entry escapes the env dir: {value!r}")
    return os.path.join(env_dir, path)


def _replace_bytes(path, data):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _scan(env_dir, needles):
    """Relative paths of the files under env_dir containing any needle."""
    env_dir = _env_dir(env_dir)
    needles = _needles(needles)
    found = []
    for dirpath, _dirs, files in os.walk(env_dir):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                if not stat.S_ISREG(os.lstat(path).st_mode):
                    continue
                with open(path, "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            if any(n in data for n in needles):
                found.append(os.path.relpath(path, env_dir))
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("old_prefix")
    parser.add_argument("env_dir")
    parser.add_argument("--write-list", action="store_true")
    try:
        args = parser.parse_args(argv)
        old = _old_prefix(args.old_prefix)
        env_dir = _env_dir(args.env_dir)
    except ValueError as exc:
        parser.error(str(exc))

    # conda files carry the prefix in both slash directions
    replacements = [
        (old.replace("/", "\\").encode("utf-8"), env_dir.replace("/", "\\").encode("utf-8")),
        (old.replace("\\", "/").encode("utf-8"), env_dir.replace("\\", "/").encode("utf-8")),
    ]
    list_path = os.path.join(env_dir, LIST_NAME)

    if args.write_list:
        found = _scan(env_dir, [o for o, _ in replacements])
        _replace_bytes(list_path, ("\n".join(found) + "\n").encode("utf-8"))
        print(f"prefix fixup: listed {len(found)} files containing the build prefix")
        return 0

    if os.path.isfile(list_path):
        with open(list_path, encoding="utf-8") as fh:
            try:
                candidates = [_listed_path(env_dir, line)
                              for line in fh.read().splitlines() if line]
            except ValueError as exc:
                parser.error(str(exc))
    else:
        candidates = [os.path.join(env_dir, rel)
                      for rel in _scan(env_dir, [o for o, _ in replacements])]

    rewritten = 0
    skipped_binary = []
    for path in candidates:
        try:
            if not stat.S_ISREG(os.lstat(path).st_mode):
                continue
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if not any(o in data for o, _ in replacements):
            continue
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            skipped_binary.append(path)
            continue
        for o, n in replacements:
            data = data.replace(o, n)
        try:
            _replace_bytes(path, data)
            rewritten += 1
        except OSError:
            pass
    marker = os.path.join(env_dir, ".pxviewer-prefix")
    _replace_bytes(marker, env_dir.encode("utf-8"))
    print(f"prefix fixup: rewrote {rewritten} files under {env_dir}")
    if skipped_binary:
        print(f"skipped {len(skipped_binary)} binary files containing the old prefix")
    return 0


if __name__ == "__main__":
    sys.exit(main())
