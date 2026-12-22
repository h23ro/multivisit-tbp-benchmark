"""Image loading for the PanDerm embedding scripts in this folder.

An image that cannot be read (missing file, broken or truncated data, unsupported format) gets no
embedding: it is left out of the output CSV, listed with its error in <output name>_unreadable.csv
next to that CSV, and the script ends with exit code 1. No placeholder input is ever embedded.
"""
import csv
from pathlib import Path

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

SHOWN_IN_WARNING = 5  # unreadable images printed at the end; the CSV lists all of them


class ImageDataset(Dataset):
    """Gives (path, image tensor, None) for a readable image and (path, None, error) otherwise."""

    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        # Some libraries allow truncated files globally; here a truncated file counts as unreadable.
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(path) as img:
                tensor = self.transform(img.convert("RGB"))
        except Exception as exc:  # missing file, undecodable or truncated data, failed transform
            return path, None, f"{type(exc).__name__}: {exc}"
        return path, tensor, None


def collate_readable(items):
    """DataLoader collate_fn: (images or None, their paths, [(path, error) for each unreadable image])."""
    readable = [(path, tensor) for path, tensor, error in items if error is None]
    unreadable = [(path, error) for path, _, error in items if error is not None]
    if not readable:
        return None, [], unreadable
    return torch.stack([tensor for _, tensor in readable]), [path for path, _ in readable], unreadable


class UnreadableImages:
    """Writes unreadable images to <output name>_unreadable.csv (image_path, error) as they occur."""

    def __init__(self, output_csv):
        output = Path(output_csv)
        self.path = output.with_name(output.stem + "_unreadable.csv")
        self.count = 0
        self.examples = []
        if self.path.exists():
            self.path.unlink()  # a list left by an earlier run no longer applies

    def add(self, failures):
        if not failures:
            return
        new_file = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["image_path", "error"])
            writer.writerows(failures)
        self.count += len(failures)
        self.examples.extend(failures[:SHOWN_IN_WARNING - len(self.examples)])

    def report(self):
        """Prints a warning if any image was unreadable; returns the exit code (1 if so, else 0)."""
        if self.count == 0:
            return 0
        print(f"WARNING: {self.count} image(s) could not be read and got no embedding.")
        print(f"  All of them are listed, with the error, in {self.path}")
        for path, error in self.examples:
            print(f"  {path}: {error}")
        if self.count > len(self.examples):
            print(f"  ... and {self.count - len(self.examples)} more")
        return 1
