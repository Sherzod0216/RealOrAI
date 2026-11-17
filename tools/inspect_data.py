"""Prints the structure of the Defactify / MS COCOAI dataset (columns, splits, label values) without downloading it all."""
import itertools

from datasets import load_dataset, get_dataset_split_names
from huggingface_hub import list_repo_files

REPO = "Rajarshi-Roy-research/Defactify_Image_Dataset"
files = list_repo_files(REPO, repo_type="dataset")
print(len(files), "files; first:", files[:30])
print("splits:", get_dataset_split_names(REPO))
for split in get_dataset_split_names(REPO):
    ds = load_dataset(REPO, split=split, streaming=True)
    print("==", split, ds.features)
    for row in itertools.islice(ds, 12):
        print({k: (v if not hasattr(v, "size") else f"<image {v.size} {v.mode}>") for k, v in row.items()})
