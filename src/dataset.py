
import pandas as pd
import torch

from torch.utils.data import Dataset
from src.preprocessing import preprocess_pair


class CASIASplicingDataset(Dataset):

    def __init__(self, csv_path, augment=False):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        mask_path = (
            row["mask"]
            if pd.notna(row["mask"])
            else None
        )

        image, mask = preprocess_pair(
            row["image"],
            mask_path,
            self.augment
        )

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(float(row["label"]), dtype=torch.float32)
        )
