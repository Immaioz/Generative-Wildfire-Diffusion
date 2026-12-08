import json
import os

import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse


argument_parser = argparse.ArgumentParser(description="Convert NPY files to NPZ format with optional resizing.")
argument_parser.add_argument("--resize", action="store_true", help="Resize images to width 128 while maintaining aspect ratio.")
args = argument_parser.parse_args()
resize = args.resize

# Layout dei canali, copiato da AFSeq/dataset/afseq_loader.py.
LANDCOVER_CLASSES = 17
CHANNELS = (["elevation", "slope", "aspect"]
            + [f"landcover_{k}" for k in range(1, LANDCOVER_CLASSES + 1)]
            + ["ndvi", "evi", "et",
               "lst", "dew", "rh", "wind_speed", "wind_dir", "pressure",
               "precipitation", "refl_i1", "refl_i2", "refl_m11", "fire"])
N_STATIC = 3 + LANDCOVER_CLASSES + 3
CHANNELS_JSON = {
    "npz_key": "data",
    "resize": {"width": 128, "height": "proportional", "interp": "nearest"} if resize else None,
    "static": CHANNELS[:N_STATIC],
    "daily": CHANNELS[N_STATIC:],
    "active": ["active_fire_mask", "detection_hour_utc"],
}

# Directory di partenza e destinazione
input_root = 'AFSeq/afseq_cache'
output_root = input_root + "_npz_resize" if resize else input_root + "_npz"

os.makedirs(output_root, exist_ok=True)

with open(os.path.join(output_root, "channels.json"), "w", encoding="utf-8") as f:
    json.dump(CHANNELS_JSON, f, indent=2)
    f.write("\n")

# Ricerca ricorsiva di tutti gli .npy
all_files = [
    os.path.relpath(os.path.join(root, filename), input_root)
    for root, dirs, files in os.walk(input_root)
    for filename in files
    if filename.endswith(".npy")
]

all_files.sort()

for filename in tqdm(all_files, desc="Conversione NPY -> NPZ"):
    input_path = os.path.join(input_root, filename)

    # Se il file è dentro active, rimuove active dal percorso
    # e lo aggiunge come prefisso al nome del file.
    relative_dir = os.path.dirname(filename)
    basename = os.path.splitext(os.path.basename(filename))[0]

    if os.path.basename(relative_dir) == "active":
        relative_dir = os.path.dirname(relative_dir)
        basename = "active_" + basename

    output_dir = os.path.join(output_root, relative_dir)
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, basename + ".npz")

    arr = np.load(input_path)  # (canali, H, W)

    if resize:
        h, w = arr.shape[-2:]
        wsize = max(1, int(round(w / h * 128)))

        # Ridimensionamento canale per canale
        out = np.empty((arr.shape[0], 128, wsize), dtype=arr.dtype)

        for c in range(arr.shape[0]):
            img = Image.fromarray(arr[c])
            img = img.resize((wsize, 128), Image.Resampling.NEAREST)
            out[c] = np.asarray(img)

        np.savez_compressed(output_path, data=out)

    else:
        np.savez_compressed(output_path, data=arr)

print(f"Conversione completata. File elaborati: {len(all_files)}")
