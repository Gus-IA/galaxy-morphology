"""Download Galaxy10 DECaLS (2.5 GB) and verify its checksum."""

import hashlib
from pathlib import Path

import requests

URL = "https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5"
SHA256 = "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571"
DEST = Path(__file__).resolve().parent.parent / "data" / "Galaxy10_DECals.h5"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    DEST.parent.mkdir(exist_ok=True)
    if not DEST.exists():
        part = DEST.with_suffix(".part")
        with requests.get(URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            done = 0
            with open(part, "wb") as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    print(f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB", end="")
        part.rename(DEST)
        print()
    ok = sha256_of(DEST) == SHA256
    print(
        "Checksum OK" if ok else "Checksum MISMATCH: delete the file and download again"
    )


if __name__ == "__main__":
    main()
