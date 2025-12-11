import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair
from functools import partial
import torch_dct
import torch.nn.functional as F
import math


class WRD(nn.Module):
    def __init__(self, channels):
        super(WRD, self).__init__()
        # self.conv11 = nn.Conv2d(4*channels, 4*channels, 1, groups=4)
        self.out = nn.Sequential(
            nn.Conv2d(3 * channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
        )
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        # low = self.conv11(torch.cat([x1, x2, x3, x4], dim=1))
        x_12 = x1 + x2 - x3 - x4
        x_13 = x1 - x2 + x3 - x4
        x_14 = x1 - x2 - x3 + x4
        low = torch.cat([x_12, x_13, x_14], dim=1)
        return self.pool(x) + self.out(low)

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)
    
class BFF(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1, low_rate=0.7, high_rate=0.01):
        super(BFF, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels*3, in_channels, kernel_size = 3, stride = stride, padding = 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, out_channels, 3, 1 ,1),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.ReLU(True)

        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

        self.low_rate = low_rate
        self.high_rate = high_rate

    def forward(self, x):
        B, C, H, W = x.size()
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)

        fre = torch_dct.dct_2d(x)
        fre1 = torch.zeros_like(fre)
        fre1[:,:,:math.ceil(H*self.low_rate),:math.ceil(W*self.low_rate)] = fre[:,:,:math.ceil(H*self.low_rate),:math.ceil(W*self.low_rate)]
        fre2 = fre.clone()
        fre2[:,:,:math.ceil(H*self.high_rate),:math.ceil(W*self.high_rate)] = torch.zeros((B,C,math.ceil(W*self.high_rate),math.ceil(W*self.high_rate)))

        out1, out2 = torch_dct.idct_2d(fre1), torch_dct.idct_2d(fre2)
        out = self.conv(torch.cat([x, out1, out2], dim=1))

        out += residual
        out = self.act(out)
        return out
    
class Res_CBAM_block(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Res_CBAM_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out

class Res_CBAM_block_7x7(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Res_CBAM_block_7x7, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 7, stride = stride, padding = 3)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None
        # self.fliter = FilterBlock(in_channels, out_channels)

        # self.ca = ChannelAttention(out_channels)
        # self.sa = SpatialAttention()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        # edge = self.fliter(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        # out = self.ca(out) * out
        # out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out

        
class FGARNet(nn.Module):
    def __init__(self, num_classes, input_channels, num_blocks, nb_filter):
        super(FGARNet, self).__init__()
        self.relu = nn.ReLU(inplace = True)
        self.pool  = nn.MaxPool2d(2, 2)
        self.down0 = WRD(nb_filter[0])
        self.down1 = WRD(nb_filter[1])
        self.down2 = WRD(nb_filter[2])
        self.down3 = WRD(nb_filter[3])

        self.up    = nn.Upsample(scale_factor=2,   mode='bilinear', align_corners=True)
        self.down  = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)

        self.up_4  = nn.Upsample(scale_factor=4,   mode='bilinear', align_corners=True)
        self.up_8  = nn.Upsample(scale_factor=8,   mode='bilinear', align_corners=True)
        self.up_16 = nn.Upsample(scale_factor=16,  mode='bilinear', align_corners=True)

        # self.conv0_0 = Multi_Stem(nb_filter[0])
        self.conv0_0 = self._make_layers(BFF, Res_CBAM_block, input_channels, nb_filter[0])
        self.conv1_0 = self._make_layers(BFF, Res_CBAM_block, nb_filter[0],  nb_filter[1], num_blocks[0])
        self.conv2_0 = self._make_layers(BFF, Res_CBAM_block, nb_filter[1],  nb_filter[2], num_blocks[1])
        self.conv3_0 = self._make_layers(BFF, Res_CBAM_block, nb_filter[2],  nb_filter[3], num_blocks[2])
        self.conv4_0 = self._make_layers(BFF, Res_CBAM_block, nb_filter[3],  nb_filter[4], num_blocks[3])
        
        self.conv3_1 = self._make_layer(Res_CBAM_block, nb_filter[3] + nb_filter[4], nb_filter[3], num_blocks[2])
        self.conv2_2 = self._make_layer(Res_CBAM_block, nb_filter[2] + nb_filter[3], nb_filter[2], num_blocks[1])
        self.conv1_3 = self._make_layer(Res_CBAM_block, nb_filter[1] + nb_filter[2], nb_filter[1], num_blocks[0])
        self.conv0_4 = self._make_layer(Res_CBAM_block, nb_filter[0] + nb_filter[1], nb_filter[0])
        self.conv0_4_final = self._make_layer(Res_CBAM_block, nb_filter[0]*5, nb_filter[0])

        self.conv0_4_1x1 = nn.Conv2d(nb_filter[4], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_3_1x1 = nn.Conv2d(nb_filter[3], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_2_1x1 = nn.Conv2d(nb_filter[2], nb_filter[0], kernel_size=1, stride=1)
        self.conv0_1_1x1 = nn.Conv2d(nb_filter[1], nb_filter[0], kernel_size=1, stride=1)

        self.final  = nn.Conv2d (nb_filter[0], num_classes, kernel_size=1)


    def _make_layer(self, block, input_channels,  output_channels, num_blocks=1):
        layers = []
        layers.append(block(input_channels, output_channels))
        for i in range(num_blocks-1):
            layers.append(block(output_channels, output_channels))
        return nn.Sequential(*layers)
    
    def _make_layers(self, block1, block2, input_channels,  output_channels, num_blocks=1):
        layers = []
        layers.append(block1(input_channels, output_channels))
        for i in range(num_blocks-1):
            layers.append(block2(output_channels, output_channels))
        return nn.Sequential(*layers)

    def forward(self, input):
        x0_0 = self.conv0_0(input)

        x1_0 = self.conv1_0(self.down0(x0_0))
        x2_0 = self.conv2_0(self.down1(x1_0))
        x3_0 = self.conv3_0(self.down2(x2_0))
        x4_0 = self.conv4_0(self.down3(x3_0))

        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, self.up(x1_3)], 1))

        Final_x0_4 = self.conv0_4_final(torch.cat([self.up_16(self.conv0_4_1x1(x4_0)),self.up_8(self.conv0_3_1x1(x3_1)),
                       self.up_4 (self.conv0_2_1x1(x2_2)),self.up  (self.conv0_1_1x1(x1_3)), x0_4], 1))

        output = self.final(Final_x0_4)
        return output
    
if __name__ == '__main__':
    net = FGARNet(num_classes=1, num_blocks=[3, 4, 6, 3], nb_filter=[16, 32, 64, 128, 256], input_channels=3)
    print(net)