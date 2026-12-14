# CRNN: residual CNN (1x32x160 -> 256x1x40) + 2 katmanlı BiLSTM + Linear. Ham logit döndürür.
import torch.nn as nn

import config


class ResidualBlock(nn.Module):
    """Conv-BN-ReLU-Conv-BN (+kısayol) -> ReLU. Kanal değişirse kısayol 1x1 conv + BN."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class CRNN(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, channels=config.CNN_CHANNELS,
                 lstm_hidden=config.LSTM_HIDDEN, lstm_layers=config.LSTM_LAYERS,
                 lstm_dropout=config.LSTM_DROPOUT, seq_dropout=config.SEQ_DROPOUT, head_dropout=0.1):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),  # 32x160
            ResidualBlock(c1, c1), nn.MaxPool2d((2, 2)),        # 16x80
            ResidualBlock(c1, c2), nn.MaxPool2d((2, 2)),        # 8x40
            ResidualBlock(c2, c3), nn.MaxPool2d((2, 1)),        # 4x40
            ResidualBlock(c3, c4), nn.MaxPool2d((2, 1)),        # 2x40
            nn.Conv2d(c4, c4, (2, 1), bias=False), nn.BatchNorm2d(c4), nn.ReLU(inplace=True),  # 1x40
        )
        self.seq_dropout = nn.Dropout(seq_dropout)
        self.lstm = nn.LSTM(c4, lstm_hidden, num_layers=lstm_layers, bidirectional=True,
                            dropout=lstm_dropout if lstm_layers > 1 else 0.0)
        self.head_dropout = nn.Dropout(head_dropout)
        self.fc = nn.Linear(2 * lstm_hidden, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def set_head_dropout(self, p):
        """Ön eğitim 0.1, ince ayar 0.25-0.3."""
        self.head_dropout.p = p

    def forward(self, x):
        # x: (B, 1, 32, 160)
        f = self.cnn(x)                                   # (B, 256, 1, 40)
        if f.shape[2] != 1:
            raise RuntimeError(f'CNN çıkış yüksekliği 1 olmalı, gelen {tuple(f.shape)}')
        f = f.squeeze(2).permute(2, 0, 1).contiguous()   # (T=40, B, 256)
        f = self.seq_dropout(f)
        f, _ = self.lstm(f)                               # (T, B, 256)
        return self.fc(self.head_dropout(f))              # (T, B, 37) ham logit


def count_parameters(model):
    cnn = sum(p.numel() for p in model.cnn.parameters())
    lstm = sum(p.numel() for p in model.lstm.parameters())
    head = sum(p.numel() for p in model.fc.parameters())
    return {'cnn': cnn, 'lstm': lstm, 'head': head, 'total': cnn + lstm + head}
