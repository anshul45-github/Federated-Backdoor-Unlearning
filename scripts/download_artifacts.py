"""Download and verify the seed-42 evaluate-only checkpoint bundle."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


REPOSITORY = "anshul45-github/Federated-Backdoor-Unlearning"
RELEASE_TAG = "seed42-eval-v1"
ASSET_NAME = "seed42-evaluate-only.zip"
ASSET_SHA256 = "c09e1541ba5a974ac5ce0006873cbe51a51cb2ac1f942ce3167141e3e8928f0f"
ASSET_URL = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}/{ASSET_NAME}"
PAYLOAD = {"manifest.json"} | {
    f"checkpoints/{partition}/{endpoint}.pt"
    for partition in ("iid", "noniid")
    for endpoint in ("g29", "attacked", "federaser_ecal2", "tcug2_plus_3")
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_verified(archive_path, directory):
    if sha256_file(archive_path) != ASSET_SHA256:
        raise ValueError("ZIP SHA-256 does not match the pinned bundle digest")

    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(PAYLOAD) + 1 or set(names) != PAYLOAD | {"SHA256SUMS"}:
            raise ValueError("ZIP members do not match the seed-42 bundle")

        checksum_text = archive.read("SHA256SUMS").decode("ascii")
        entries = [line.split("  ", 1) for line in checksum_text.splitlines()]
        if len(entries) != len(PAYLOAD) or any(len(entry) != 2 for entry in entries):
            raise ValueError("Invalid SHA256SUMS file")
        checksums = {name: checksum for checksum, name in entries}
        if checksums.keys() != PAYLOAD:
            raise ValueError("SHA256SUMS does not cover every payload file")

        for name in sorted(PAYLOAD):
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != checksums[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (directory / "SHA256SUMS").write_bytes(checksum_text.encode("ascii"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seed42-evaluate-only-extracted"))
    parser.add_argument("--archive", type=Path, help="Verify and extract an existing ZIP instead of downloading it.")
    args = parser.parse_args(argv)
    output = args.output_dir.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".seed42-download-", dir=output.parent) as temp:
            staging = Path(temp)
            archive_path = args.archive
            if archive_path is None:
                archive_path = staging / ASSET_NAME
                with urlopen(ASSET_URL, timeout=60) as response, archive_path.open("wb") as target:
                    shutil.copyfileobj(response, target)
            payload_dir = staging / "payload"
            payload_dir.mkdir()
            extract_verified(archive_path, payload_dir)
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Output already exists: {output}")
            payload_dir.rename(output)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Artifact download failed: {error}\n")

    print(f"Verified and extracted eight checkpoints to {output}")


if __name__ == "__main__":
    main()
