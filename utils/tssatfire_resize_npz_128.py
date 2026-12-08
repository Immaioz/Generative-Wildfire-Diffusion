"""Ridimensiona a 128 (lato lungo) tutte le immagini dentro ts_satfire_npz/**/*.npz.

Le immagini sono le mappe spaziali (H, W) di `data`: shape (T, C, H, W) o
(T,) di array (C, H, W). L'aspect ratio e' preservato: il lato lungo diventa
128, l'altro resta proporzionale (quindi per immagini quasi quadrate -> 128x128).

Output in ts_satfire_npz_128/ con la stessa struttura di cartelle; i file gia'
presenti vengono saltati, quindi lo script e' riavviabile.
Uso: python resize_npz_128.py [sorgente] [destinazione]
"""
import ctypes
import gc
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SIZE = 128
SRC = "ts_satfire_npz"
DST = "ts_satfire_npz_128"


def free_memory():
    """Libera gli array e restituisce l'heap al sistema (glibc)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_images(data):
    """Normalizza i due layout: (T, C, H, W) oppure lista (T,) di (C, H, W).

    Nel secondo caso C puo' variare tra i timestep (array ragged), quindi la
    lista viene mantenuta e restituita cosi' com'e'.
    """
    if data.ndim == 4:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 4:
            raise ValueError(f"shape inattesa dopo la conversione: {arr.shape}")
        return arr
    if data.ndim == 1:
        imgs = [np.asarray(x, dtype=np.float32) for x in data]
        for i, img in enumerate(imgs):
            if img.ndim != 3:
                raise ValueError(f"shape inattesa in data[{i}]: {img.shape}")
        return imgs
    raise ValueError(f"shape inattesa: {data.shape}")


def target_size(h, w):
    """Lato lungo = SIZE, l'altro in proporzione (minimo 1)."""
    s = SIZE / max(h, w)
    return max(1, round(w * s)), max(1, round(h * s))


def resize_images(arr):
    """arr: (T, C, H, W) -> (T, C, nh, nw)."""
    t, c, h, w = arr.shape
    nw, nh = target_size(h, w)
    out = np.empty((t, c, nh, nw), np.float32)
    for i in range(t):
        for j in range(c):
            out[i, j] = cv2.resize(arr[i, j], (nw, nh), interpolation=cv2.INTER_NEAREST)
    return out


def resize_ragged(imgs):
    """Lista di (C, H, W) con C variabile -> stesso layout con H, W ridotti."""
    h, w = imgs[0].shape[1:]
    nw, nh = target_size(h, w)
    out = np.empty(len(imgs), dtype=object)
    for i, img in enumerate(imgs):
        out[i] = np.stack(
            [cv2.resize(ch, (nw, nh), interpolation=cv2.INTER_NEAREST) for ch in img]
        )
    return out, h, w, nh, nw


def resize_metadata(metadata, old_h, old_w, new_h, new_w):
    """Aggiorna la georeferenziazione al nuovo pixel size (bounds invariati)."""
    out = []
    for m in metadata:
        m = dict(m)
        tr = m.get("transform")
        if tr is not None:
            tr = list(tr)
            tr[0] *= old_w / new_w
            tr[4] *= old_h / new_h
            m["transform"] = tuple(tr)
            m["resolution"] = (abs(tr[0]), abs(tr[4]))
        out.append(m)
    return np.array(out, dtype=object)


def process_one(args):
    src, dst = map(Path, args)
    if dst.exists():
        return f"skip {dst}"

    with np.load(src, allow_pickle=True) as f:
        arr = load_images(f["data"])  # l'object array viene liberato subito dopo la conversione
        metadata = f["metadata"]
        band_names = f["band_names"]
        files = f["files"]

    if isinstance(arr, np.ndarray):
        old_h, old_w = arr.shape[2:]
        out = resize_images(arr)
        new_h, new_w = out.shape[2:]
    else:
        out, old_h, old_w, new_h, new_w = resize_ragged(arr)
    meta = resize_metadata(metadata, old_h, old_w, new_h, new_w)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, data=out, metadata=meta, band_names=band_names, files=files)
    os.replace(tmp, dst)
    del out, arr, meta
    return f"ok {src.parent.name}/{src.name} {old_h}x{old_w} -> {new_h}x{new_w}"


def main():
    src_root = Path(sys.argv[1] if len(sys.argv) > 1 else SRC)
    dst_root = Path(sys.argv[2] if len(sys.argv) > 2 else DST)

    # dal piu' piccolo al piu' grande: se un file enorme esaurisce la RAM,
    # tutto il resto e' gia' stato fatto (e un rerun salta i file completati).
    jobs = sorted((src.stat().st_size, src) for src in src_root.rglob("*.npz"))

    bar = tqdm(jobs, desc="resize", unit="file")
    for _, src in bar:
        dst = dst_root / src.relative_to(src_root)
        bar.set_postfix_str(f"{src.parent.name}/{src.name}", refresh=False)
        try:
            process_one((str(src), str(dst)))
        except Exception as e:
            tqdm.write(f"ERRORE {src}: {type(e).__name__}: {e}")
        finally:
            free_memory()


if __name__ == "__main__":
    main()
