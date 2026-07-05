import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.seg_hrnet_config import get_hrnet_cfg
import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt


def show(mask):
    m = mask.permute(0, 2, 3, 1).cpu().detach().numpy()[0]
    print(m.shape)
    numpy_array = (m * 255).astype(np.uint8)
    print(numpy_array.shape)
    plt.imshow(numpy_array)
    plt.show()

class RA(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RA, self).__init__()
        self.convert = nn.Conv2d(in_channel, out_channel, 1)
        self.convs = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(out_channel, 1, 3, padding=1),
        )
        self.channel = out_channel
        self.getmask = nn.Sequential(
            nn.Conv2d(in_channels=out_channel, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1))

    def forward(self, x, y):
        a = torch.sigmoid(-y)
        x = self.convert(x)
        x = a.expand(-1, self.channel, -1, -1).mul(x)
        y = y + self.convs(x)
        x = torch.sigmoid(self.getmask(y.clone()))
        return y, x

# def SobelGenerator(in_chan, out_chan):
#     filter_x = np.array([
#         [1, 0, -1],
#         [2, 0, -2],
#         [1, 0, -1],
#     ]).astype(np.float32)
#     filter_y = np.array([
#         [1, 2, 1],
#         [0, 0, 0],
#         [-1, -2, -1],
#     ]).astype(np.float32)
#
#     filter_x = filter_x.reshape((1, 1, 3, 3))
#     filter_x = np.repeat(filter_x, in_chan, axis=1)
#     filter_x = np.repeat(filter_x, out_chan, axis=0)
#
#     filter_y = filter_y.reshape((1, 1, 3, 3))
#     filter_y = np.repeat(filter_y, in_chan, axis=1)
#     filter_y = np.repeat(filter_y, out_chan, axis=0)
#
#     filter_x = torch.from_numpy(filter_x)
#     filter_y = torch.from_numpy(filter_y)
#
#     filter_x = nn.Parameter(filter_x, requires_grad=False)
#     filter_y = nn.Parameter(filter_y, requires_grad=False)
#
#     conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
#     conv_x.weight = filter_x
#     conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
#     conv_y.weight = filter_y
#
#     sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
#     sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
#     return sobel_x, sobel_y
#
# def run_sobel(conv_x, conv_y, input):
#
#     g_x = conv_x(input)
#     g_y = conv_y(input)
#     g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
#     return torch.sigmoid(g) * input
#
# class EPB(nn.Module):
#     def __init__(self, s1_in_channels, s1_out_channels, s4_in_channels, s4_out_channels):
#         super(EPB, self).__init__()
#         self.s1_conv1 = nn.Conv2d(s1_in_channels, s1_out_channels, kernel_size=1, stride=1, padding=0)
#         self.s4_conv1 = nn.Conv2d(s4_in_channels, s4_out_channels, kernel_size=1, stride=1, padding=0)
#         # concat here
#         sum_channels = s1_out_channels + s4_out_channels
#         self.conv2 = nn.Conv2d(sum_channels, 18, kernel_size=3, stride=1, padding=1)
#         self.relu = nn.ReLU()
#         self.bn = nn.BatchNorm2d(18)
#         self.conv3 = nn.Conv2d(18, 1, kernel_size=1, stride=1, padding=0)
#
#     def forward(self, s1, s4):
#         s1 = self.s1_conv1(s1)
#         s4 = self.s4_conv1(s4)
#         s4 = F.interpolate(s4, size=s1.size()[2:], mode='bilinear', align_corners=True)
#         x = torch.cat([s1, s4], dim=1)
#         x = self.conv2(x)
#         x = self.relu(x)
#         x = self.bn(x)
#         x = self.conv3(x)
#         x = torch.sigmoid(x)
#         return x


class NLCDetection(nn.Module):
    def __init__(self, args):
        super(NLCDetection, self).__init__()

        self.crop_size = args['crop_size']

        FENet_cfg = get_hrnet_cfg()

        num_channels = FENet_cfg['STAGE4']['NUM_CHANNELS']

        feat1_num, feat2_num, feat3_num, feat4_num = num_channels


        self.ra4 = RA(feat4_num, feat4_num)
        self.ra3 = RA(feat3_num, feat4_num)
        self.ra2 = RA(feat2_num, feat4_num)
        self.ra1 = RA(feat1_num, feat4_num)

    def forward(self, feat):
        """
            inputs :
                feat : a list contains features from s1, s2, s3, s4
            COCOLaMa:
                mask1: COCOLaMa mask ( B X 1 X H X W)
                pred_cls: COCOLaMa cls (B X 4)
        """
        s1, s2, s3, s4 = feat

        if s1.shape[2:] == self.crop_size:
            pass
        else:
            s1 = F.interpolate(s1, size=self.crop_size, mode='bilinear', align_corners=True)
            s2 = F.interpolate(s2, size=[i // 2 for i in self.crop_size], mode='bilinear', align_corners=True)
            s3 = F.interpolate(s3, size=[i // 4 for i in self.crop_size], mode='bilinear', align_corners=True)
            s4 = F.interpolate(s4, size=[i // 8 for i in self.crop_size], mode='bilinear', align_corners=True)

        # edge_prediction

        # RA
        m4 = torch.sigmoid(self.ra4.getmask(s4))
        s4 = F.interpolate(s4, size=s3.size()[2:], mode='bilinear', align_corners=True)
        s3, m3 = self.ra3(s3, s4)

        s3 = F.interpolate(s3, size=s2.size()[2:], mode='bilinear', align_corners=True)
        s2, m2 = self.ra2(s2, s3)

        s2 = F.interpolate(s2, size=s1.size()[2:], mode='bilinear', align_corners=True)
        s1, m1 = self.ra1(s1, s2)

        # show(m4)
        # show(m3)
        # show(m2)
        # show(m1)

        return m1, m2, m3, m4
        # mask4, z4 = self.getmask4(s4)
        # mask4U = F.interpolate(mask4, size=s3.size()[2:], mode='bilinear', align_corners=True)
        #
        # s3 = s3 * mask4U
        # mask3, z3 = self.getmask3(s3)
        # mask3U = F.interpolate(mask3, size=s2.size()[2:], mode='bilinear', align_corners=True)
        #
        # s2 = s2 * mask3U
        # mask2, z2 = self.getmask2(s2)
        # mask2U = F.interpolate(mask2, size=s1.size()[2:], mode='bilinear', align_corners=True)
        #
        # s1 = s1 * mask2U
        # mask1, z1 = self.getmask1(s1)
        #
        # return mask1, mask2, mask3, mask4, edge_prediction
