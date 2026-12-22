"""PanDerm-Large image embeddings for the images listed in a CSV file.

Model: PanDerm_Large_LP (ViT-L/16) from the official PanDerm repository, with the checkpoint
panderm_ll_data6_checkpoint-499.pth (SHA-256 23405e92f853c6f7ac9da80ccf4cfde84d4feb22cd9d7b98c7e850e3875554b2).
The vector of an image is the class token after the final LayerNorm (1,024 values); preprocessing is
PanDerm's evaluation transform (resize 256, centre crop 224, ImageNet statistics).

check_panderm_checkpoint.load_panderm_encoder() stops the run unless the encoder weights come from the
checkpoint, and an interrupted run is resumed only with the same checkpoint. Images that are missing or
cannot be decoded are listed in <output name>_unreadable.csv instead of being embedded.

    export PANDERM_CHECKPOINT=checkpoint/panderm_ll_data6_checkpoint-499.pth
    python features/extract_panderm_embeddings.py --list tables/multimodal_longitudinal_table_v2.csv \
        --out features/uq/panderm_embeddings.csv

Image paths are used as listed (relative paths start from the current folder). PanDerm's code is taken
from PanDerm/classification, or from the folder in PANDERM_CODE.
"""
import sys
import os
sys.path.append(os.environ.get("PANDERM_CODE", "PanDerm/classification"))

import argparse
import csv
import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from check_panderm_checkpoint import load_panderm_encoder  # stops if the PanDerm weights did not load
from check_panderm_checkpoint import start_or_resume_output  # stops if the output was made with other weights
from readable_images import ImageDataset, UnreadableImages, collate_readable  # lists unreadable images instead of embedding them

torch.set_num_threads(os.cpu_count())

# Official PanDerm-Large weights (PanDerm README); override with the PANDERM_CHECKPOINT environment variable.
CHECKPOINT = os.environ.get("PANDERM_CHECKPOINT", "checkpoint/panderm_ll_data6_checkpoint-499.pth")
MODEL_NAME = "PanDerm_Large_LP"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", required=True, help="CSV file with the image paths")
    parser.add_argument("--column", default="image_path", help="column of the image paths")
    parser.add_argument("--out", required=True, help="output CSV (image_path, embedding); appended to on resume")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    output_csv = args.out

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    print("Loading model...")
    model, eval_transform = load_panderm_encoder(CHECKPOINT, model_name=MODEL_NAME)

    model = model.to(device)
    model.eval()

    print("Model loaded")

    df = pd.read_csv(args.list, low_memory=False)
    image_paths = df[args.column].tolist()

    # A new output gets a record of the checkpoint; an existing one is resumed only with the same checkpoint.
    if start_or_resume_output(output_csv, CHECKPOINT, MODEL_NAME):
        print("Resume detected (same checkpoint as the existing output)...")

        df_existing = pd.read_csv(output_csv)
        done_paths = set(df_existing["image_path"])

    else:
        done_paths = set()

    image_paths = [p for p in image_paths if p not in done_paths]

    print("Remaining images:", len(image_paths))

    dataset = ImageDataset(image_paths, eval_transform)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_readable
    )
    unreadable = UnreadableImages(output_csv)

    file_exists = os.path.exists(output_csv)

    with open(output_csv, "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["image_path", "embedding"])

        print("Starting embedding extraction...")

        with torch.no_grad():
            for batch, paths, failures in tqdm(loader):

                unreadable.add(failures)
                if batch is None:
                    continue

                batch = batch.to(device)

                feats = model.forward_features(batch, is_train=False)
                feats = feats.cpu().numpy()

                for path, feat in zip(paths, feats):
                    writer.writerow([path, feat.tolist()])

                f.flush()

    print("DONE")
    exit_code = unreadable.report()
    if exit_code:
        print("  They are not in the output file, so the next run tries them again.")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
