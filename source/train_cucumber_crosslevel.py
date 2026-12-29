"""训练 CrossLevel 黄瓜八分类模型。"""

import argparse
import multiprocessing
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.classify.train import ClassificationTrainer

from cucumber_crosslevel_modules import CrossLevelClassify

ROOT = Path(__file__).resolve().parent


def attach_crosslevel(model):
    layers = model.model
    old = layers[10]
    head = CrossLevelClassify(old, shallow_channels=128)
    head.i, head.f, head.type = old.i, [4, 9], 'CrossLevelClassify'
    head.np = sum(p.numel() for p in head.parameters())
    layers[10] = head
    model.save = sorted(set(model.save) | {4, 9})
    return model


class CucumberCrossLevelTrainer(ClassificationTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return attach_crosslevel(super().get_model(cfg, weights, verbose))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True,
                        help='包含 train、val、test 的数据集目录')
    options = parser.parse_args()
    config = yaml.safe_load((ROOT / 'train_config.yaml').read_text(encoding='utf-8'))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    weights = ROOT / 'inputs/yolo11n-cls.pt'
    model = YOLO(str(weights))
    # CPU设备初始化可能重设线程数，训练开始时再固定一次。
    model.add_callback('on_train_start', lambda _: torch.set_num_threads(4))
    model.train(trainer=CucumberCrossLevelTrainer, data=str(options.data),
                model=str(weights), project=str(ROOT / 'runs'),
                name='crosslevel_480_seed44', **config)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
