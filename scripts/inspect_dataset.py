import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.dataset_loader import CRNNDataset

train_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'dataset', 'crnn_data_final', 'train')

ds = CRNNDataset('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', train_dir)

print('train_dir', train_dir)
print('samples', len(ds))
if len(ds) > 0:
    img, target, tlen, label = ds[0]
    print('first label', label)
    print('first target length', tlen.item())
    print('first target tokens', target[:min(10, len(target))].numpy())
