import torch
import torch.nn as nn


CHAR_LIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
NUM_CLASSES = len(CHAR_LIST) + 1


class CRNN(nn.Module):
    def __init__(self, img_channel=1, hidden_size=256, num_classes=NUM_CLASSES):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(img_channel, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
        )

        self.rnn = nn.LSTM(512, hidden_size, bidirectional=True, batch_first=False)
        self.dropout = nn.Dropout(0.5)
        self.rnn2 = nn.LSTM(hidden_size * 2, hidden_size, bidirectional=True, batch_first=False)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LSTM, nn.GRU)):
            for name, param in module.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)
                    if isinstance(module, nn.LSTM) and param.dim() == 1:
                        n = param.size(0)
                        param.data[n // 4:n // 2].fill_(1.0)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = torch.nan_to_num(conv, nan=0.0, posinf=1e6, neginf=-1e6)
        conv = torch.clamp(conv, min=-1e3, max=1e3)
        conv = conv.permute(2, 0, 1)

        output, _ = self.rnn(conv)
        output = self.dropout(output)
        output, _ = self.rnn2(output)

        time_steps, batch_size, hidden_size = output.size()
        output = output.view(time_steps * batch_size, hidden_size)
        output = self.fc(output)
        output = output.view(time_steps, batch_size, -1)
        return output
