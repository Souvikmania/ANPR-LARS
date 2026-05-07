import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from recognition.train_crnn import CRNN, CHAR_LIST
from training.dataset_loader import CRNNDataset, collate_fn_crnn

train_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'dataset', 'crnn_data_final', 'train')

ds = CRNNDataset(CHAR_LIST, train_dir)
loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn_crnn)

model = CRNN(num_classes=len(CHAR_LIST) + 1)
model.eval()

for batch in loader:
    images, targets, target_lengths, labels = batch
    print('labels', labels)
    print('target lengths', target_lengths)
    preds = model(images)
    print('preds', preds.shape, torch.isnan(preds).any(), preds.min().item(), preds.max().item())
    preds_log = torch.nn.functional.log_softmax(preds, dim=2)
    print('logsoftmax nan?', torch.isnan(preds_log).any(), preds_log.min().item(), preds_log.max().item())
    criterion = torch.nn.CTCLoss(blank=0, reduction='mean')
    T,B,C = preds.shape
    pred_lengths = torch.full(size=(B,), fill_value=T, dtype=torch.long)
    loss = criterion(preds_log, targets, pred_lengths, target_lengths)
    print('loss', loss)
    break
