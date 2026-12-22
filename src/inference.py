import cv2
import numpy as np
import torch

from src.preprocessing import IMG_SIZE, rgb_to_array


@torch.no_grad()
def predict_loader(model, loader, device):
    """Ordre conservé (loader sans shuffle). -> dict(labels, cls_prob, seg_prob float16, masks uint8)."""
    model.eval()
    labels, cls_p, seg_p, masks = [], [], [], []
    for x, m, y in loader:
        cls, seg = model(x.to(device))
        labels.append(y.numpy().astype(int))
        cls_p.append(torch.sigmoid(cls).squeeze(1).cpu().numpy())
        seg_p.append(torch.sigmoid(seg)[:, 0].cpu().numpy().astype(np.float16))
        masks.append(m[:, 0].numpy().astype(np.uint8))
    return dict(labels=np.concatenate(labels), cls_prob=np.concatenate(cls_p),
                seg_prob=np.concatenate(seg_p), masks=np.concatenate(masks))


@torch.no_grad()
def predict_arrays(model, rgbs, device, batch_size: int = 16):
    """Liste d'images RGB uint8 (taille quelconque) -> (probabilités de splicing, cartes 256x256)."""
    model.eval()
    probs, maps = [], []
    for i in range(0, len(rgbs), batch_size):
        x = torch.from_numpy(np.stack([rgb_to_array(r) for r in rgbs[i:i + batch_size]])).to(device)
        cls, seg = model(x)
        probs.append(torch.sigmoid(cls).squeeze(1).cpu().numpy())
        maps.append(torch.sigmoid(seg)[:, 0].cpu().numpy())
    return np.concatenate(probs), np.concatenate(maps)


def mask_to_original_size(seg_prob_256: np.ndarray, h: int, w: int, thr: float = 0.5) -> np.ndarray:
    resized = cv2.resize(seg_prob_256.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return (resized >= thr).astype(np.uint8)
