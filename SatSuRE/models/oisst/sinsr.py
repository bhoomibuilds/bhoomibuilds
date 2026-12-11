import math
import torch
import torch.nn as nn


############################################################
# Time Embedding
############################################################

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):

        half = self.dim // 2

        emb = math.log(10000) / (half - 1)

        emb = torch.exp(
            torch.arange(half, device=t.device) * -emb
        )

        emb = t[:, None] * emb[None, :]

        emb = torch.cat(
            [torch.sin(emb), torch.cos(emb)],
            dim=1
        )

        return emb


############################################################
# Residual Block
############################################################

class ResBlock(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 time_dim):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            3,
            padding=1
        )

        self.time_proj = nn.Linear(
            time_dim,
            out_channels
        )

        self.act = nn.SiLU()

        if in_channels != out_channels:

            self.skip = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1
            )

        else:

            self.skip = nn.Identity()

    ########################################################

    def forward(self,
                x,
                t):

        h = self.act(
            self.conv1(x)
        )

        emb = self.time_proj(t)

        h = h + emb[:, :, None, None]

        h = self.act(
            self.conv2(h)
        )

        return h + self.skip(x)


############################################################
# Self Attention
############################################################

class Attention(nn.Module):

    def __init__(self,
                 channels):

        super().__init__()

        self.qkv = nn.Conv2d(
            channels,
            channels * 3,
            kernel_size=1
        )

        self.proj = nn.Conv2d(
            channels,
            channels,
            kernel_size=1
        )

    ########################################################

    def forward(self, x):

        B, C, H, W = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B,
            3,
            C,
            H * W
        )

        q = qkv[:, 0]
        k = qkv[:, 1]
        v = qkv[:, 2]

        attn = torch.softmax(
            q.transpose(1, 2) @ k / (C ** 0.5),
            dim=-1
        )

        out = attn @ v.transpose(1, 2)

        out = out.transpose(1, 2)

        out = out.reshape(B, C, H, W)

        return self.proj(out) + x


############################################################
# SinSR Network
############################################################

class SinSR(nn.Module):

    def __init__(
            self,
            in_channels=1,
            out_channels=1,
            base_channels=64,
            time_dim=256):

        super().__init__()

        ####################################################

        self.time_embed = TimeEmbedding(time_dim)

        ####################################################

        self.input = nn.Conv2d(
            in_channels,
            base_channels,
            3,
            padding=1
        )

        ####################################################

        self.down1 = ResBlock(
            base_channels,
            128,
            time_dim
        )

        self.attn1 = Attention(128)

        ####################################################

        self.down2 = ResBlock(
            128,
            256,
            time_dim
        )

        ####################################################

        self.middle = ResBlock(
            256,
            256,
            time_dim
        )

        ####################################################

        self.up1 = ResBlock(
            256,
            128,
            time_dim
        )

        self.attn2 = Attention(128)

        ####################################################

        self.up2 = ResBlock(
            128,
            base_channels,
            time_dim
        )

        ####################################################

        self.output = nn.Conv2d(
            base_channels,
            out_channels,
            3,
            padding=1
        )

    ########################################################

    def forward(self, x):

        t = torch.zeros(
            x.size(0),
            device=x.device
        )

        t = self.time_embed(t)

        x0 = self.input(x)

        d1 = self.down1(
            x0,
            t
        )

        d1 = self.attn1(d1)

        d2 = self.down2(
            d1,
            t
        )

        mid = self.middle(
            d2,
            t
        )

        u1 = self.up1(
            mid,
            t
        )

        u1 = self.attn2(u1)

        u2 = self.up2(
            u1,
            t
        )

        out = self.output(u2)

        return x + out