from argparse import ArgumentParser
from pathlib import Path
import shutil
import pickle
import io

import lmdb
import pandas as pd
from PIL import Image
from tqdm import tqdm

parser = ArgumentParser(parents=[])

parser.add_argument(
    "--frames_dir",
    type=str,
    default="PHOENIX-2014-T/features/fullFrame-210x260px",
)

parser.add_argument(
    "--csv_dir",
    type=str,
    default="data/phoenix2014t",
)

parser.add_argument(
    "--lmdb_dir",
    type=str,
    default="phoenix2014t/lmdb_videos",
)

parser.add_argument(
    "--delete_bad",
    action="store_true",
    help="remove broken/incomplete lmdbs so that a re-run recreates them",
)

params, unknown = parser.parse_known_args()


def check(name, split):
    lmdb_path = Path(params.lmdb_dir) / name
    if not lmdb_path.is_dir():
        return "missing"
    num_pngs = len(list((Path(params.frames_dir) / split / name).glob("*.png")))
    try:
        with lmdb.open(
            path=str(lmdb_path), readonly=True, lock=False, readahead=False
        ).begin(write=False) as txn:
            raw = txn.get(key="details".encode("ascii"))
            if raw is None:
                return "no details (incomplete)"
            details = pickle.loads(raw)
            if details["id"] != name:
                return f"wrong id {details['id']}"
            if details["num_frames"] != num_pngs:
                return f"num_frames {details['num_frames']} != {num_pngs} pngs"
            last = txn.get(key=f"{details['num_frames'] - 1}".encode("ascii"))
            Image.open(io.BytesIO(last)).verify()
    except Exception as e:
        return f"error {e}"
    return None


bad = []
for split in ["train", "dev", "test"]:
    df = pd.read_csv(f"{params.csv_dir}/PHOENIX-2014-T.{split}.corpus.csv", sep="|")
    for name in tqdm(df.name.unique(), desc=split):
        err = check(name, split)
        if err is not None:
            bad.append((split, name, err))

for split, name, err in bad:
    print(f"BAD {split} {name}: {err}")
    if params.delete_bad and err != "missing":
        shutil.rmtree(Path(params.lmdb_dir) / name)

print(f"{len(bad)} bad/missing lmdbs")
exit(1 if bad else 0)
