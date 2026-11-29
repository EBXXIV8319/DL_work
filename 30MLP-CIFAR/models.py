import torch
import torch.nn as nn
import torch.nn.functional as F

from linear import FeedForward, Linear, PatchEmbedding
from normalization import ChannelLayerNorm, LayerNorm


class MixerBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.token_norm = LayerNorm(width)
        self.token_mlp = FeedForward(64, 64)
        self.channel_norm = LayerNorm(width)
        self.channel_mlp = FeedForward(width, 256)

    def forward(self, x):
        tokens = self.token_norm(x).transpose(1, 2)
        x = x + self.token_mlp(tokens).transpose(1, 2)
        return x + self.channel_mlp(self.channel_norm(x))


class MLPMixer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 128
        self.embed = PatchEmbedding(width)
        self.blocks = nn.Sequential(*(MixerBlock(width) for _ in range(8)))
        self.norm = LayerNorm(width)
        self.head = Linear(width, 10)

    def forward(self, x):
        x = self.blocks(self.embed(x))
        return self.head(self.norm(x).mean(dim=1))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = ChannelLayerNorm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = ChannelLayerNorm(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)

    def forward(self, x):
        residual = F.relu(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        return F.relu(residual + self.shortcut(x))


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            ChannelLayerNorm(48),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ConvBlock(48, 48),
            ConvBlock(48, 48),
            ConvBlock(48, 96, stride=2),
            ConvBlock(96, 96),
            ConvBlock(96, 192, stride=2),
            ConvBlock(192, 192),
        )
        self.head = Linear(192, 10)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(x.mean(dim=(2, 3)))


class SelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = Linear(width, 3 * width)
        self.output = Linear(width, width)

    def forward(self, x):
        batch, tokens, width = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        x = F.scaled_dot_product_attention(query, key, value)
        return self.output(x.transpose(1, 2).reshape(batch, tokens, width))


class TransformerBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention_norm = LayerNorm(width)
        self.attention = SelfAttention(width, heads=4)
        self.ffn_norm = LayerNorm(width)
        self.ffn = FeedForward(width, 256)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 128
        self.embed = PatchEmbedding(width)
        self.class_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.empty(1, 65, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*(TransformerBlock(width) for _ in range(12)))
        self.norm = LayerNorm(width)
        self.head = Linear(width, 10)

    def forward(self, x):
        x = self.embed(x)
        token = self.class_token.expand(x.size(0), -1, -1)
        x = self.blocks(torch.cat((token, x), dim=1) + self.position)
        return self.head(self.norm(x[:, 0]))


MODELS = {"mlp": MLPMixer, "cnn": ResidualCNN, "vit": VisionTransformer}
LEARNING_RATES = {"mlp": 0.001, "cnn": 0.001, "vit": 0.0007}


def build_model(name, device):
    model = MODELS[name]().to(device)
    if name == "cnn":
        model = model.to(memory_format=torch.channels_last)
    return model
