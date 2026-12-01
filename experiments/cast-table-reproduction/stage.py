"""Check or reconstruct a sealed CAST Table 1 execution directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(raw):
    return sha256(raw).hexdigest()


def file_sha(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Invalid package member: " + name)
    return path


def read_profile(job, profile):
    manifest = (HERE / relative(profile["manifest"])).read_bytes()
    rows = [line.split(maxsplit=1) for line in manifest.decode().splitlines()]
    expected = {n: h for h, n in rows}
    source = profile["source_members"]
    external = profile["external_members"]
    if (digest(manifest) != profile["manifest_sha256"] or len(expected) != len(rows)
            or source.keys() & external.keys()
            or expected != ({n: entry["sha256"] for n, entry in source.items()} | external)):
        raise ValueError("Package manifest differs: " + job)
    for name, item in source.items():
        raw = (HERE / relative(item["path"])).read_bytes()
        if digest(raw) != expected[name]:
            raise ValueError("Published source SHA-256 differs: " + name)
    return manifest


def restore(profile, manifest, assets, destination):
    if destination.exists():
        raise FileExistsError(f"Existing directory: {destination}")
    if assets.is_file() and file_sha(assets) != profile["package_sha256"]:
        raise ValueError("Original ZIP SHA-256 differs")
    if not (assets.is_dir() or assets.is_file()):
        raise FileNotFoundError(assets)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cast-table-stage-", dir=destination.parent) as tmp:
        output = Path(tmp) / "payload"
        output.mkdir()

        def put(name, raw):
            path = output / relative(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            if path.suffix == ".sh":
                path.chmod(0o755)

        for member, item in profile["source_members"].items():
            put(member, (HERE / relative(item["path"])).read_bytes())
        archive = ZipFile(assets) if assets.is_file() else None
        try:
            for member, check in profile["external_members"].items():
                raw = (archive.read(profile["package_prefix"] + member) if archive
                       else (assets / relative(member)).read_bytes())
                if digest(raw) != check:
                    raise ValueError("Provided asset SHA-256 differs: " + member)
                put(member, raw)
        finally:
            if archive:
                archive.close()
        put("SHA256SUMS", manifest)
        output.rename(destination)
    print("RESTORED", destination)


def main():
    profiles = json.loads((HERE / "profiles.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=[*sorted(profiles), "all"])
    parser.add_argument("--assets", type=Path, help="Original sealed ZIP or authorized external asset directory")
    parser.add_argument("--output", type=Path, help="New destination directory")
    args = parser.parse_args()
    if bool(args.assets) != bool(args.output) or (args.output and args.job == "all"):
        parser.error("provide --assets and --output together for a single Job ID")
    jobs = sorted(profiles) if args.job == "all" else [args.job]
    for job in jobs:
        profile = profiles[job]
        manifest = read_profile(job, profile)
        print("SOURCE_VERIFIED", job, len(profile["source_members"]), "external", len(profile["external_members"]))
        if args.output:
            restore(profile, manifest, args.assets, args.output)


if __name__ == "__main__":
    main()
