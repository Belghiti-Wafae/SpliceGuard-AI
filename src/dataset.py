import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing import is_missing, preprocess_pair


class CASIASplicingDataset(Dataset):
    """Accepte un chemin CSV ou un DataFrame (colonnes : image, mask, label).

    Validation à la construction : une image falsifiée DOIT avoir un masque, une authentique
    n'en a pas. Plus de masque « silencieusement vide » (cause possible du bug du notebook 05).
    """

    def __init__(self, source, augment: bool = False):
        df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
        self.df = df.reset_index(drop=True)
        self.augment = augment
        missing = self.df[(self.df.label == 1) & self.df["mask"].map(is_missing)]
        if len(missing):
            raise ValueError(f"{len(missing)} images falsifiées sans masque, ex. : {missing.image.head(3).tolist()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mask_path = None if is_missing(row["mask"]) else row["mask"]
        image, mask = preprocess_pair(row["image"], mask_path, self.augment)
        return (torch.from_numpy(image), torch.from_numpy(mask),
                torch.tensor(float(row["label"]), dtype=torch.float32))
