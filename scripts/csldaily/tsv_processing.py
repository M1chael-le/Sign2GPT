from argparse import ArgumentParser
from pathlib import Path
import pickle
import pandas as pd

parser = ArgumentParser()
parser.add_argument("--label_dir", type=str, default="csldaily/sentence_label")
parser.add_argument("--out", type=str, default="data/csldaily/data.tsv")
params, unknown = parser.parse_known_args()

with open(f"{params.label_dir}/csl2020ct_v2.pkl", "rb") as f:
    data = pickle.load(f)
df = pd.DataFrame(data["info"])

df_split = pd.read_csv(f"{params.label_dir}/split_1.txt", sep="|")

dict_split = df_split.set_index("name").to_dict()["split"]

df["split"] = df["name"].replace(dict_split)

df = df[df.split.isin(["train", "dev", "test"])]

Path(params.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(params.out, sep="\t", index=False)
