import torch
import torch.nn as nn
import torch.nn.functional as F

import functools

from collections import OrderedDict

import torch.utils.checkpoint as checkpoint

from typing import Sequence, Union
from einops import rearrange
from .layers import DoubleConv, Down, Up, OutConv, OrientedConv



class Yushi3D(nn.Module):
    def __init__(self,
                 n_channels,
                 n_classes,
                 base_c=64,
                 bilinear=True,
                 layer_num=0,
                 n_segments=0,
                 use_checkpoint=False):
        super().__init__()
        self.n_channels = n_channels
        self.layer_num = layer_num
        self.n_segments = n_segments
        self.use_checkpoint = use_checkpoint

 
        self.inc = DoubleConv(1, base_c, is_pooling=True)

        self.down1 = Down(base_c * 1, base_c * 2)
        self.oriented_down1 = OrientedConv(base_c * 2, base_c * 2, kernel_size=5, layer_num=self.layer_num, n_segments=self.n_segments, is_corr=False)


        self.down2 = Down(base_c * 2, base_c * 3)
        self.oriented_down2 = OrientedConv(base_c * 3, base_c * 3, kernel_size=5, layer_num=self.layer_num, n_segments=self.n_segments, is_corr=True)


        self.down3 = Down(base_c * 3, base_c * 4)
        self.oriented_down3 = OrientedConv(base_c * 4, base_c * 4, kernel_size=5, layer_num=self.layer_num, n_segments=self.n_segments, is_corr=True)

        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 4, base_c * 8 // factor)
        self.oriented_down4 = OrientedConv(base_c * 8 // factor, base_c * 8 // factor, kernel_size=5, layer_num=self.layer_num, n_segments=self.n_segments, is_corr=True)
        
        self.up1 = Up(base_c * 8// factor * self.n_segments, base_c * 6 // factor * self.n_segments, bilinear)

        self.up2 = Up(base_c * 6 // factor * self.n_segments, base_c * 4 // factor * self.n_segments, bilinear)

        self.up3 = Up(base_c * 4 // factor * self.n_segments, base_c * 2 // factor * self.n_segments, bilinear)

        self.up4 = Up(base_c * 2 // factor * self.n_segments, base_c * 1, bilinear)

        self.outc = OutConv(base_c, n_classes)


    def forward(self, x):
        B, T, L, H, W = x.shape
        x = rearrange(x, 'b t l h w -> (b l) t h w')
        
        input_img = x

        x = rearrange(x, 'b t h w -> (b t) 1 h w')


        if self.training:
        
            x1 = self.inc(x)
            
            x2 = checkpoint.checkpoint(self.down1, x1)
            x2 = checkpoint.checkpoint(self.oriented_down1, x2)

            x3 = checkpoint.checkpoint(self.down2, x2)
            x3 = checkpoint.checkpoint(self.oriented_down2, x3)

            x4 = checkpoint.checkpoint(self.down3, x3)
            x4 = checkpoint.checkpoint(self.oriented_down3, x4)

            x5 = checkpoint.checkpoint(self.down4, x4)
            x5 = checkpoint.checkpoint(self.oriented_down4, x5)


            x4 = rearrange(x4, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)
            x5 = rearrange(x5, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)


            x = checkpoint.checkpoint(self.up1, x5, x4)

            x3 = rearrange(x3, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)

            x = checkpoint.checkpoint(self.up2, x, x3)

            x2 = rearrange(x2, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)

            x = checkpoint.checkpoint(self.up3, x, x2)

            x1 = rearrange(x1, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)

            x = checkpoint.checkpoint(self.up4, x, x1)

            x = F.upsample(x, scale_factor=2, mode='bilinear', align_corners=True)

            diffY = input_img.size()[2] - x.size()[2]
            diffX = input_img.size()[2] - x.size()[2]
            x = F.pad(x, [diffX // 2, diffX - diffY // 2, diffY // 2, diffY - diffY // 2])

            x = self.outc(x)

            x = rearrange(x, '(b l) t h w -> b t l h w', l=self.layer_num)
        
        else:
            x1 = self.inc(x)
            
            x2 = self.down1(x1)
            x2 = self.oriented_down1(x2)

            x3 = self.down2(x2)
            x3 = self.oriented_down2(x3)

            x4 = self.down3(x3)
            x4 = self.oriented_down3(x4)

            x5 = self.down4(x4)
            x5 = self.oriented_down4(x5)


            x4 = rearrange(x4, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)
            x5 = rearrange(x5, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)


            x = self.up1(x5, x4)

            x3 = rearrange(x3, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)

            x = self.up2(x, x3)

            x2 = rearrange(x2, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)

            x = self.up3(x, x2)

            x1 = rearrange(x1, '(b l t) c h w -> (b l) (t c) h w', l=self.layer_num, t=self.n_segments)

            x = self.up4(x, x1)

            x = F.upsample(x, scale_factor=2, mode='bilinear', align_corners=True)

            diffY = input_img.size()[2] - x.size()[2]
            diffX = input_img.size()[2] - x.size()[2]
            x = F.pad(x, [diffX // 2, diffX - diffY // 2, diffY // 2, diffY - diffY // 2])

            x = self.outc(x)

            x = rearrange(x, '(b l) t h w -> b t l h w', l=self.layer_num)
        
            

        return x
        






class CorrFormerMultiLayer(nn.Module):
    def __init__(self, in_len, out_len, height, width, **kwargs) -> None:
        super().__init__()
        self.net = Yushi3D(n_channels=1, n_classes=20, base_c=16, layer_num=7, n_segments=10)
    
    def forward(self, x):
        out = self.net(x)
        return out
