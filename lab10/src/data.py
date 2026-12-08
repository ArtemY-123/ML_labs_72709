import gzip
import struct
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .model import LAB

DATA_DIR = LAB / "data" / "FashionMNIST" / "raw"
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
TEST_FILES = {
    "t10k-images-idx3-ubyte": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
TEST_SEED = 42


def read_idx(directory, name):
    path = Path(directory) / name
    if path.is_file():
        return path.read_bytes()
    compressed = path.with_suffix(".gz")
    if compressed.is_file():
        content = compressed.read_bytes()
    elif name in TEST_FILES:
        with urlopen(SOURCE + compressed.name, timeout=60) as response:
            content = response.read()
    else:
        raise FileNotFoundError(f"Place the Fashion-MNIST file {name} in {directory}.")

    if name in TEST_FILES and sha256(content).hexdigest() != TEST_FILES[name]:
        raise ValueError(f"Fashion-MNIST checksum mismatch for {compressed.name}.")
    if not compressed.is_file():
        compressed.parent.mkdir(parents=True, exist_ok=True)
        compressed.write_bytes(content)
    return gzip.decompress(content)


def read_images(directory, split):
    data = read_idx(directory, f"{split}-images-idx3-ubyte")
    magic, count, rows, columns = struct.unpack_from(">IIII", data)
    if (magic, rows, columns) != (2051, 28, 28):
        raise ValueError("Unexpected Fashion-MNIST image file header.")
    return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(count, rows, columns)


def fixed_test_set(directory=DATA_DIR, size=1000):
    images = read_images(directory, "t10k")
    data = read_idx(directory, "t10k-labels-idx1-ubyte")
    magic, count = struct.unpack_from(">II", data)
    labels = np.frombuffer(data, dtype=np.uint8, offset=8)
    if magic != 2049 or count != len(images) or count != len(labels):
        raise ValueError("Unexpected Fashion-MNIST labels file header or count.")
    indices = np.random.default_rng(TEST_SEED).choice(count, size, replace=False)
    return images[indices].astype(np.float32) / np.float32(255), labels[indices]
