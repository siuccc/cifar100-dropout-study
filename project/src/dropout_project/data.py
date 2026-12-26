"""CIFAR-100 binary data loading with a fixed, train-only preprocessing recipe.

Only PyTorch and the Python standard library are required. Binary records contain
one coarse-label byte, one fine-label byte, then planar red/green/blue pixels.
The official source documents this format and archive checksum:
https://www.cs.toronto.edu/~kriz/cifar.html

Preparing the training data parses only train.bin. Test labels/images are parsed
only by the explicit load_test_data call after checkpoint selection. Verifying
the archive checksum necessarily streams the compressed archive as opaque bytes.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
from typing import Dict, Tuple, Union
import urllib.request

import torch


ARCHIVE_NAME = "cifar-100-binary.tar.gz"
ARCHIVE_URL = "https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz"
ARCHIVE_MD5 = "03b5dce01913d631647c71ecec9e9cb8"
SOURCE_URL = "https://www.cs.toronto.edu/~kriz/cifar.html"
TRAIN_MEMBER = "cifar-100-binary/train.bin"
TEST_MEMBER = "cifar-100-binary/test.bin"
NUM_CLASSES = 100
PIXELS_PER_CHANNEL = 32 * 32
IMAGE_VALUES = 3 * PIXELS_PER_CHANNEL
RECORD_BYTES = 2 + IMAGE_VALUES
TRAIN_COUNT = 50000
TEST_COUNT = 10000
TRAIN_PER_CLASS = 500
TEST_PER_CLASS = 100
VALIDATION_PER_CLASS = 50
_CHUNK_BYTES = 1024 * 1024


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_archive(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError("CIFAR-100 binary archive not found: {}".format(path))
    observed = _md5(path)
    if observed != ARCHIVE_MD5:
        raise ValueError(
            "CIFAR-100 archive checksum mismatch at {}: expected {}, got {}. "
            "The existing file was preserved; move it aside explicitly before downloading again."
            .format(path, ARCHIVE_MD5, observed)
        )
    return observed


def _download_archive(data_dir: Path) -> Path:
    """Stream to a temporary file, verify it, then atomically publish without overwrite."""
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / ARCHIVE_NAME
    if destination.exists():
        _verify_archive(destination)
        return destination
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".cifar-100-", suffix=".part", dir=str(data_dir)
    )
    temporary = Path(temporary_name)
    try:
        digest = hashlib.md5()
        with os.fdopen(descriptor, "wb") as output:
            with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
                while True:
                    block = response.read(_CHUNK_BYTES)
                    if not block:
                        break
                    digest.update(block)
                    output.write(block)
            output.flush()
            os.fsync(output.fileno())
        observed = digest.hexdigest()
        if observed != ARCHIVE_MD5:
            raise ValueError(
                "Downloaded CIFAR-100 checksum mismatch: expected {}, got {}. "
                "No cached archive was installed.".format(ARCHIVE_MD5, observed)
            )
        try:
            # Same-directory hard linking is atomic and fails if another process
            # has created the destination. os.replace could silently overwrite it.
            os.link(str(temporary), str(destination))
        except FileExistsError:
            _verify_archive(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def _ensure_archive(data_dir: Union[str, Path], download: bool = False) -> Path:
    directory = Path(data_dir)
    archive = directory / ARCHIVE_NAME
    if archive.exists():
        _verify_archive(archive)
    elif download:
        archive = _download_archive(directory)
    else:
        raise FileNotFoundError(
            "Missing {}. Download the official binary archive into this directory, "
            "or rerun preparation with download=True.".format(archive)
        )
    return archive


def _parse_binary_records(
    payload: bytes, *, expected_count: int, expected_per_class: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate record length and fine-label counts before returning owned tensors."""
    expected_bytes = expected_count * RECORD_BYTES
    if len(payload) != expected_bytes:
        raise ValueError(
            "Invalid CIFAR-100 record length: expected {} bytes for {} records, got {}."
            .format(expected_bytes, expected_count, len(payload))
        )
    if expected_count <= 0 or expected_per_class <= 0:
        raise ValueError("Expected record and class counts must be positive.")
    if expected_count != NUM_CLASSES * expected_per_class:
        raise ValueError("Expected record count must equal 100 times the per-class count.")
    # A writable buffer avoids torch.frombuffer's warning about immutable bytes.
    records = torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(
        expected_count, RECORD_BYTES
    )
    if bool((records[:, 0] >= 20).any()):
        raise ValueError("CIFAR-100 coarse labels must be in the range 0 through 19.")
    labels = records[:, 1].to(dtype=torch.long)
    if bool((labels >= NUM_CLASSES).any()):
        raise ValueError("CIFAR-100 fine labels must be in the range 0 through 99.")
    counts = torch.bincount(labels, minlength=NUM_CLASSES)
    if not torch.equal(counts, torch.full((NUM_CLASSES,), expected_per_class, dtype=torch.long)):
        raise ValueError("CIFAR-100 fine-label class counts do not match the official split.")
    images = records[:, 2:].contiguous()
    return images, labels


def _read_binary_member(
    archive: Path, member_name: str, *, expected_count: int, expected_per_class: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read one exact regular-file member without extracting paths to disk."""
    if member_name not in (TRAIN_MEMBER, TEST_MEMBER):
        raise ValueError("Only the official train.bin or test.bin member may be read.")
    with tarfile.open(archive, mode="r:gz") as handle:
        matches = [member for member in handle.getmembers() if member.name == member_name]
        if len(matches) != 1:
            raise ValueError("Archive must contain exactly one {} member.".format(member_name))
        member = matches[0]
        expected_bytes = expected_count * RECORD_BYTES
        if not member.isfile() or member.size != expected_bytes:
            raise ValueError("CIFAR-100 member is not a regular file of the expected size.")
        source = handle.extractfile(member)
        if source is None:
            raise ValueError("Cannot open CIFAR-100 archive member {}.".format(member_name))
        with source:
            payload = source.read(expected_bytes + 1)
    return _parse_binary_records(
        payload, expected_count=expected_count, expected_per_class=expected_per_class
    )


def _stratified_indices(
    labels: torch.Tensor,
    split_seed: int,
    *,
    validation_per_class: int = VALIDATION_PER_CLASS,
    expected_per_class: int = TRAIN_PER_CLASS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample each fine class with a dedicated CPU RNG; return sorted original indices."""
    if not isinstance(split_seed, int) or isinstance(split_seed, bool) or not 0 <= split_seed < 2**63:
        raise ValueError("split_seed must be an integer in [0, 2**63).")
    if labels.device.type != "cpu" or labels.dtype != torch.long or labels.ndim != 1:
        raise ValueError("Fine labels must be a one-dimensional CPU torch.long tensor.")
    if not 0 < validation_per_class < expected_per_class:
        raise ValueError("Validation count must be positive and smaller than each class.")
    if labels.numel() != NUM_CLASSES * expected_per_class:
        raise ValueError("Unexpected training label count for the stratified split.")
    if bool(((labels < 0) | (labels >= NUM_CLASSES)).any()):
        raise ValueError("Fine labels must lie in [0, 99].")
    generator = torch.Generator(device="cpu").manual_seed(split_seed)
    train_parts, validation_parts = [], []
    for class_id in range(NUM_CLASSES):
        candidates = torch.nonzero(labels == class_id, as_tuple=False).flatten()
        if candidates.numel() != expected_per_class:
            raise ValueError("Every fine class must have the expected number of training images.")
        shuffled = candidates[torch.randperm(expected_per_class, generator=generator)]
        validation_parts.append(shuffled[:validation_per_class])
        train_parts.append(shuffled[validation_per_class:])
    return torch.cat(train_parts).sort().values, torch.cat(validation_parts).sort().values


def _channel_statistics(images: torch.Tensor, batch_size: int = 512) -> Tuple[torch.Tensor, torch.Tensor]:
    """Population RGB statistics over training pixels scaled to [0, 1], in float64."""
    _validate_images(images)
    if images.shape[0] == 0 or batch_size <= 0:
        raise ValueError("Channel statistics require nonempty training data and a positive batch size.")
    if images.device.type != "cpu":
        raise ValueError("Compute preprocessing statistics on the CPU training images.")
    totals = torch.zeros(3, dtype=torch.float64)
    squared_totals = torch.zeros(3, dtype=torch.float64)
    for start in range(0, images.shape[0], batch_size):
        values = images[start : start + batch_size].to(torch.float64).reshape(-1, 3, PIXELS_PER_CHANNEL)
        values.div_(255.0)
        totals += values.sum(dim=(0, 2))
        squared_totals += values.square().sum(dim=(0, 2))
    pixels_per_channel = images.shape[0] * PIXELS_PER_CHANNEL
    mean = totals / pixels_per_channel
    variance = (squared_totals / pixels_per_channel - mean.square()).clamp_min(0.0)
    std = variance.sqrt()
    if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all()) or bool((std <= 0).any()):
        raise ValueError("Training channel statistics must be finite with positive population standard deviations.")
    return mean, std


def _validate_images(images: torch.Tensor) -> None:
    if images.dtype != torch.uint8 or images.ndim != 2 or images.shape[1] != IMAGE_VALUES:
        raise ValueError("Images must be a torch.uint8 tensor with shape [N, 3072] in planar RGB order.")


def prepare_data(data_dir: Union[str, Path], split_seed: int = 4163, download: bool = False) -> Dict:
    """Prepare 45k training/5k validation images without parsing official test records."""
    archive = _ensure_archive(data_dir, download=download)
    all_images, all_labels = _read_binary_member(
        archive, TRAIN_MEMBER, expected_count=TRAIN_COUNT, expected_per_class=TRAIN_PER_CLASS
    )
    train_indices, validation_indices = _stratified_indices(all_labels, split_seed)
    train_x, train_y = all_images[train_indices], all_labels[train_indices]
    validation_x, validation_y = all_images[validation_indices], all_labels[validation_indices]
    mean, std = _channel_statistics(train_x)
    return {
        "train_x": train_x,
        "train_y": train_y,
        "val_x": validation_x,
        "val_y": validation_y,
        "mean": mean,
        "std": std,
        "train_indices": train_indices,
        "val_indices": validation_indices,
        "archive_md5": ARCHIVE_MD5,
        "checks": {
            "archive_md5_verified": True,
            "fine_label_class_counts_verified": True,
            "split_seed": split_seed,
            "train_count": int(train_y.numel()),
            "validation_count": int(validation_y.numel()),
            "train_class_counts": torch.bincount(train_y, minlength=NUM_CLASSES).tolist(),
            "validation_class_counts": torch.bincount(validation_y, minlength=NUM_CLASSES).tolist(),
            "split_method": "Per-class randperm with dedicated CPU generator; first 50 per class held out; returned indices sorted",
            "training_only_channel_statistics": True,
            "statistics_dtype": "float64",
            "standard_deviation": "population over pixels scaled to [0,1]",
            "test_records_parsed": False,
            "archive_source": ARCHIVE_URL,
        },
    }


def load_test_data(data_dir: Union[str, Path]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Explicitly load official test images and fine labels after checkpoint selection."""
    archive = _ensure_archive(data_dir, download=False)
    return _read_binary_member(
        archive, TEST_MEMBER, expected_count=TEST_COUNT, expected_per_class=TEST_PER_CLASS
    )


def preprocess_batch(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: Union[str, torch.device],
) -> torch.Tensor:
    """Standardize a uint8 planar RGB batch and return float32 flattened inputs."""
    _validate_images(x)
    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError("RGB mean and standard deviation must each have shape [3].")
    if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all()) or bool((std <= 0).any()):
        raise ValueError("RGB statistics must be finite and standard deviations positive.")
    values = x.to(device=device, dtype=torch.float32).reshape(-1, 3, PIXELS_PER_CHANNEL)
    values.div_(255.0)
    values.sub_(mean.to(device=device, dtype=torch.float32).reshape(1, 3, 1))
    values.div_(std.to(device=device, dtype=torch.float32).reshape(1, 3, 1))
    return values.reshape(-1, IMAGE_VALUES)
