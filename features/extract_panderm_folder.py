"""PanDerm-Large image embeddings of all JPEG images in a folder (used for SDDI1).

Same model, checkpoint check and preprocessing as extract_panderm_embeddings.py. Output: a CSV with
image_path and emb_0 ... emb_1023, one row per readable image, sorted by path.

    export PANDERM_CHECKPOINT=checkpoint/panderm_ll_data6_checkpoint-499.pth
    python features/extract_panderm_folder.py --image-dir data/sddi1/images --out features/sddi1/embeddings_sddi1.csv
"""
import sys
import os
sys.path.append(os.environ.get("PANDERM_CODE", "PanDerm/classification"))

import argparse
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from check_panderm_checkpoint import load_panderm_encoder  # stops if the PanDerm weights did not load
from readable_images import ImageDataset, UnreadableImages, collate_readable  # lists unreadable images instead of embedding them

# Official PanDerm-Large weights (PanDerm README); override with the PANDERM_CHECKPOINT environment variable.
CHECKPOINT = os.environ.get("PANDERM_CHECKPOINT", "checkpoint/panderm_ll_data6_checkpoint-499.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", required=True, help="folder with the images (*.jpg, any case)")
    parser.add_argument("--out", required=True, help="output CSV (image_path, emb_*)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    image_dir, output_csv = Path(args.image_dir), args.out

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading model...")

    model, eval_transform = load_panderm_encoder(CHECKPOINT, model_name="PanDerm_Large_LP")

    model = model.to(device)
    model.eval()

    print("Model loaded")

    # Any case of the extension, as on Windows ("*.jpg" misses .JPG on Linux).
    image_paths = sorted([str(p) for p in image_dir.glob("*") if p.suffix.lower() == ".jpg"])

    print("Total images:", len(image_paths))

    dataset = ImageDataset(image_paths, eval_transform)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_readable
    )
    unreadable = UnreadableImages(output_csv)

    embeddings = []
    kept_paths = []

    print("Starting embedding extraction...")

    with torch.no_grad():

        for batch, paths, failures in tqdm(loader):

            unreadable.add(failures)
            if batch is None:
                continue

            batch = batch.to(device)

            feats = model.forward_features(batch, is_train=False)

            embeddings.append(feats.cpu().numpy())
            kept_paths.extend(paths)

    if not embeddings:
        unreadable.report()
        sys.exit(f"No embeddings written: no readable image among the {len(image_paths)} found in {image_dir}.")

    embeddings = np.vstack(embeddings)

    df = pd.DataFrame({
        "image_path": kept_paths
    })

    emb_df = pd.DataFrame(embeddings)
    emb_df.columns = [f"emb_{i}" for i in range(emb_df.shape[1])]

    final_df = pd.concat([df, emb_df], axis=1)

    final_df.to_csv(output_csv, index=False)

    print("Embeddings saved!")
    print("Shape:", embeddings.shape)
    sys.exit(unreadable.report())


if __name__ == "__main__":
    main()
