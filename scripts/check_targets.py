import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.dataset_loader import CRNNDataset
ds = CRNNDataset('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', 'dataset/crnn_data_final/train')
for i in range(min(10, len(ds))):
    img, target, tlen, label = ds[i]
    print(f'{i}: label="{label}" len={tlen.item()} target={target.tolist()}')
    if tlen.item() == 0:
        print('EMPTY TARGET!')