"""Optional check of the three UCI downloads used to prepare the local tables."""
import io
import urllib.request
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

base = Path(__file__).resolve().parent


def member(archive, name, checksum):
    raw = archive.read(name)
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Upstream bytes have changed for {name}. Review manually.")
    return raw


def fetch(path):
    with urllib.request.urlopen("https://archive.ics.uci.edu/static/public/" + path, timeout=60) as response:
        return zipfile.ZipFile(io.BytesIO(response.read()))


def equal(name, raw):
    if raw != (base / name).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError(f"Mismatch for {name}")


def main():
    for url, name, sha, stored in [
        ("52/ionosphere.zip", "ionosphere.data", "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd", "ionosphere.csv"),
        ("267/banknote+authentication.zip", "data_banknote_authentication.txt", "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9", "banknote.csv"),
    ]:
        with fetch(url) as archive:
            equal(stored, member(archive, name, sha).replace(b"\r\n", b"\n").rstrip() + b"\n")
    with fetch("80/optical+recognition+of+handwritten+digits.zip") as archive:
        train = member(archive, "optdigits.tra", "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd")
        test = member(archive, "optdigits.tes", "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8")
        values = np.loadtxt(train.splitlines(), delimiter=",", dtype=int)
        digits = "".join("".join("0123456789ABCDEFG"[v] for v in r) + "\n" for r in values)
        equal("digits.train", digits.encode("ascii"))
        x, y = load_digits(return_X_y=True)
        np.testing.assert_array_equal(np.c_[x, y], np.loadtxt(test.splitlines(), delimiter=",", dtype=int))
    print("Three tables and the digit test split agree with the UCI archives.")


if __name__ == "__main__":
    main()
