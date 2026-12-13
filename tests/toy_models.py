"""Small CPU models and data builders shared by the layered tests.

Every model is tiny, so a whole pipeline runs in milliseconds, and every
operation is a module attribute, which the relevance-propagation explainers
require. Builders seed their own generator and do not touch the global one.
"""

from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

IMAGE_SHAPE = (3, 16, 16)
SERIES_LENGTH = 24
VOCAB_SIZE = 20
# The pixel-flipping metrics flip features in ten steps by default and fail on
# inputs with fewer than eight features, so sequences are kept longer than that.
SEQUENCE_LENGTH = 12


class SmallCNN(nn.Module):
    """Two convolution blocks and a linear head for 3x16x16 images."""

    def __init__(self, n_classes: int = 3, bias: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1, bias=bias)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1, bias=bias)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 4 * 4, n_classes, bias=bias)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        return self.fc(self.flatten(x))


class CountingCNN(SmallCNN):
    """A SmallCNN that counts the samples it has been asked to classify."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_samples_seen = 0

    def forward(self, x):
        self.n_samples_seen += len(x)
        return super().forward(x)


class CheckingCNN(SmallCNN):
    """A SmallCNN that checks its input first. A branch on the values of a
    tensor is what ``torch.fx`` cannot trace.
    """

    def forward(self, x):
        if not x.isfinite().all():
            raise ValueError("The images contain values that are not finite.")
        return super().forward(x)


class DenseLayerCNN(nn.Module):
    """A dense layer as in DenseNet: ``norm1`` is registered right after
    ``conv0`` and ``norm_out`` right after ``conv2``, and both normalize a
    concatenation of features, not what the convolution before them gives.
    """

    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 3, padding=1)
        self.norm0 = nn.BatchNorm2d(4)
        self.relu0 = nn.ReLU()
        self.conv0 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(8, 6, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(6)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2d(6, 4, 3, padding=1, bias=False)
        self.norm_out = nn.BatchNorm2d(12)
        self.relu_out = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(12, n_classes)

    def forward(self, x):
        x = self.relu0(self.norm0(self.stem(x)))
        x = torch.cat([x, self.conv0(x)], 1)
        new = self.conv2(self.relu2(self.norm2(self.conv1(self.relu1(self.norm1(x))))))
        x = self.relu_out(self.norm_out(torch.cat([x, new], 1)))
        return self.fc(self.flatten(self.pool(x)))


class OutOfOrderCNN(nn.Module):
    """A network whose layers are not registered in the order of their use:
    ``second`` is registered right before a batch norm of its own width that
    normalizes what ``first`` gives.
    """

    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.first = nn.Conv2d(3, 4, 3, padding=1)
        self.second = nn.Conv2d(4, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(4, n_classes)

    def forward(self, x):
        x = self.relu1(self.norm(self.first(x)))
        return self.fc(self.flatten(self.pool(self.relu2(self.second(x)))))

    def in_order(self) -> nn.Sequential:
        """The same layers, registered in the order of their use."""
        return nn.Sequential(
            self.first, self.norm, self.relu1, self.second, self.relu2,
            self.pool, self.flatten, self.fc,
        )


def with_batch_norm_statistics(model: nn.Module) -> nn.Module:
    """Give every batch norm statistics and weights that are not the identity,
    as a trained model has them, and put the model in evaluation mode.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.running_mean.normal_()
            module.running_var.uniform_(0.5, 2.0)
            nn.init.normal_(module.weight, 1.0, 0.3)
            nn.init.normal_(module.bias, 0.0, 0.3)
    return model.eval()


def linear_classifier(
    shape: Tuple[int, ...] = (3, 8, 8), n_classes: int = 3, bias: bool = True
) -> nn.Sequential:
    """A linear model, for which the exact attributions are known."""
    n_features = int(torch.tensor(shape).prod())
    return nn.Sequential(nn.Flatten(), nn.Linear(n_features, n_classes, bias=bias))


class TinyViT(nn.Module):
    """Patch embedding, one attention block and a linear head."""

    def __init__(self, n_classes: int = 3, dim: int = 8):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 4, stride=4)
        self.attn = nn.MultiheadAttention(dim, 2, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        attended, _ = self.attn(tokens, tokens, tokens)
        return self.fc(self.norm(tokens + attended).mean(1))


class TinyTimeSeriesNet(nn.Module):
    """A 1D convolution classifier for (batch, channels, length) series."""

    def __init__(self, n_channels: int = 1, n_classes: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(n_channels, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16, n_classes)

    def forward(self, x):
        return self.fc(self.flatten(self.pool(self.relu(self.conv(x)))))


class TinyTextNet(nn.Module):
    """Token embedding, a hidden layer and mean pooling over the sequence."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, dim: int = 8, n_classes: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.fc1 = nn.Linear(dim, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, n_classes)

    def forward(self, input_ids):
        return self.fc2(self.relu(self.fc1(self.embedding(input_ids))).mean(1))


class TinyMaskedTextNet(nn.Module):
    """A text classifier that also takes an attention mask, like BERT does."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, dim: int = 8, n_classes: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, input_ids, attention_mask):
        hidden = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
        return self.fc(hidden.sum(1) / attention_mask.sum(1, keepdim=True))


class ToyVQA(nn.Module):
    """An image branch and a question branch joined by one linear layer."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, n_answers: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Embedding(vocab_size, 4)
        self.fc = nn.Linear(8, n_answers)

    def forward(self, pixel_values, input_ids):
        image = self.pool(self.relu(self.conv(pixel_values))).flatten(1)
        question = self.embedding(input_ids).mean(1)
        return self.fc(torch.cat([image, question], dim=1))


def quadrant_images(n: int, size: int = IMAGE_SHAPE[-1], seed: int = 0) -> torch.Tensor:
    """Images made of four flat quadrants plus a little noise.

    Pure noise collapses into a single segment under the default feature mask,
    which makes LIME and KernelSHAP maps constant. Quadrants give the
    segmentation something to find.
    """
    generator = torch.Generator().manual_seed(seed)
    images = torch.zeros(n, 3, size, size)
    half = size // 2
    for image in images:
        levels = torch.randn(4, 3, generator=generator) * 2
        image[:, :half, :half] = levels[0][:, None, None]
        image[:, :half, half:] = levels[1][:, None, None]
        image[:, half:, :half] = levels[2][:, None, None]
        image[:, half:, half:] = levels[3][:, None, None]
    return images + 0.05 * torch.randn(images.shape, generator=generator)


def random_series(n: int, n_channels: int = 1, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, n_channels, SERIES_LENGTH, generator=generator)


def random_token_ids(n: int, length: int = SEQUENCE_LENGTH, seed: int = 0) -> torch.Tensor:
    """Token ids in ``[1, VOCAB_SIZE)``; id 0 is left free for the mask token."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, VOCAB_SIZE, (n, length), generator=generator)


def labelled_loader(*inputs: torch.Tensor, n_classes: int, batch_size: int = 4) -> DataLoader:
    """A loader that yields ``(*inputs, labels)`` with labels cycling over classes."""
    labels = torch.arange(len(inputs[0])) % n_classes
    return DataLoader(TensorDataset(*inputs, labels), batch_size=batch_size)


def n_hooks(model: nn.Module) -> int:
    """Number of forward and backward hooks registered anywhere in a model."""
    return sum(
        len(module._forward_hooks)
        + len(module._forward_pre_hooks)
        + len(module._backward_hooks)
        + len(getattr(module, "_backward_pre_hooks", ()))
        for module in model.modules()
    )
