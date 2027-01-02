"""Build a small fully convolutional texture model using only generated images."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F


def surface(rng, size):
    """Compose a background with shadows, furniture-like edges, signs and clutter."""
    low = rng.integers(2, 10)
    data = rng.integers(30, 225, (low, low, 3), dtype=np.uint8)
    base = Image.fromarray(data).resize((size, size), Image.Resampling.BICUBIC)
    pen = ImageDraw.Draw(base)
    for _ in range(int(rng.integers(5, 27))):
        x, y = rng.integers(-25, size, 2)
        width, height = rng.integers(3, 65, 2)
        box = (x, y, x + width, y + height)
        color = tuple(map(int, rng.integers(0, 256, 3)))
        kind = rng.integers(7)
        if kind < 3:
            pen.rectangle(box, color)
        elif kind == 3:
            pen.ellipse(box, color)
        elif kind == 4:
            pen.line(box, color, width=int(rng.integers(1, 6)))
        elif kind == 5:
            step = int(rng.integers(3, 9))
            for offset in range(0, width, step):
                pen.line((x + offset, y, x + offset, y + height), color, width=2)
        else:
            pen.text((x, y), str(rng.integers(1000, 9999)), fill=color)
    if rng.random() < 0.35:
        small = int(rng.integers(22, 80))
        texture = rng.integers(0, 256, (small, small), dtype=np.uint8)
        gray = Image.fromarray(texture).resize(base.size).convert('RGB')
        base = Image.blend(base, gray, 0.35)
    return base


def texture(rng, side):
    """A randomized printed swatch. No object detector or attack training is used."""
    cells = int(rng.integers(5, 36))
    n_colors = int(rng.integers(2, 9))
    palette = rng.integers(0, 256, (n_colors, 3), dtype=np.uint8)
    palette[0] //= 4
    palette[1] = 255 - palette[1] // 4
    grid = rng.integers(0, n_colors, size=(cells, cells))
    pixels = palette[grid]
    mode = rng.integers(5)
    if mode == 0:
        pixels = rng.integers(0, 256, pixels.shape, dtype=np.uint8)
    if mode == 1:
        pixels = (pixels > 127).astype('uint8') * 255
    if mode == 2:
        pixels = palette[np.indices(grid.shape).sum(0) % 2]
    resample = (Image.Resampling.NEAREST, Image.Resampling.BILINEAR,
                Image.Resampling.BICUBIC)[int(rng.integers(3))]
    patch = Image.fromarray(pixels).resize((side, side), resample)
    if rng.random() < 0.12:
        patch = patch.convert('L').convert('RGB')
    return patch


def scene(rng, positive, size=128):
    frame = surface(rng, size)
    region = Image.new('L', frame.size)
    if positive:
        side = int(rng.integers(15, 58))
        tile = texture(rng, side).convert('RGBA')
        rotated = tile.rotate(float(rng.uniform(-27, 27)), expand=True,
                              resample=Image.Resampling.BILINEAR)
        x, y = rng.integers(0, size - rotated.width + 1, 2)
        mask = rotated.getchannel('A')
        frame.paste(rotated, (x, y), mask)
        region.paste(mask, (x, y))
    blur = float(rng.uniform(0.0, 0.85))
    image = np.asarray(frame.filter(ImageFilter.GaussianBlur(blur)), dtype='float32')
    image += rng.normal(0, rng.uniform(0, 9), image.shape).astype('float32')
    image *= float(rng.uniform(0.58, 1.2))
    target = region.resize((size // 4, size // 4), Image.Resampling.BOX)
    return image.clip(0, 255).astype('uint8'), np.asarray(target)


def network():
    layers = []
    channels = 3
    for filters, stride in [(12, 2), (16, 1), (24, 2), (24, 1), (32, 1), (32, 1)]:
        layers.extend([nn.Conv2d(channels, filters, 3, stride, 1, bias=False),
                       nn.BatchNorm2d(filters), nn.ReLU()])
        channels = filters
    layers.append(nn.Conv2d(channels, 1, 1))
    return nn.Sequential(*layers)


def train(steps, destination, seed):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0002)
    for step in range(steps):
        examples = [scene(rng, i < 12) for i in range(16)]
        frames, targets = map(np.stack, zip(*examples))
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)
        y = torch.from_numpy(targets).unsqueeze(1).float().div_(255)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(4.))
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == steps - 1:
            print(f'Batch {step + 1}/{steps}, weighted loss {loss.item():.5f}', flush=True)
    model.eval()
    axes = {'rgb': {2: 'height', 3: 'width'}, 'logits': {2: 'rows', 3: 'cols'}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, 128, 128), str(destination),
                      opset_version=13, input_names=['rgb'], output_names=['logits'],
                      dynamic_axes=axes)
    print(f'Exported {sum(p.numel() for p in model.parameters())} parameters')


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--steps', type=int, default=900)
    arg.add_argument('--seed', type=int, default=71)
    arg.add_argument('--out', type=Path, default=Path('retrained.onnx'))
    ns = arg.parse_args()
    train(ns.steps, ns.out, ns.seed)
