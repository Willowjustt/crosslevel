"""CrossLevel 分类头：拼接 P5 深层向量和 P3 池化向量。"""

import torch
from torch import nn


class CrossLevelClassify(nn.Module):
    export = False

    def __init__(self, original_head, shallow_channels=128):
        super().__init__()
        self.conv = original_head.conv
        self.pool = original_head.pool
        self.drop = original_head.drop
        original = original_head.linear
        self.deep_features = original.in_features
        self.shallow_channels = shallow_channels
        self.linear = nn.Linear(
            self.deep_features + shallow_channels,
            original.out_features,
            bias=original.bias is not None,
        ).to(device=original.weight.device, dtype=original.weight.dtype)
        # 沿用深层分类权重；P3 对应的新列保持随机初始化。
        with torch.no_grad():
            self.linear.weight[:, :self.deep_features].copy_(original.weight)
            if original.bias is not None:
                self.linear.bias.copy_(original.bias)

    def forward(self, features):
        shallow, deep = features
        deep = self.pool(self.conv(deep)).flatten(1)
        shallow = self.pool(shallow).flatten(1)
        logits = self.linear(self.drop(torch.cat((deep, shallow), dim=1)))
        if self.training:
            return logits
        probabilities = logits.softmax(1)
        return probabilities if self.export else (probabilities, logits)
