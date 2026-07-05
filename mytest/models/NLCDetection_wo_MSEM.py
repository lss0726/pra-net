# change the pos of sigmoid
# fuse HRNet feature map first
# then Progressively reverse attention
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

BN_MOMENTUM = 0.01

class HRNetFusion(nn.Module):

    def __init__(self, num_channels):
        super(HRNetFusion, self).__init__()

        self.num_channels = num_channels
        # 构建融合层 -- 自动根据模式生成对应的融合层

        self.fuse_layers = nn.ModuleList([])
        outchannel = self.num_channels[0]  # keep max channel -- 统一目标通道数
        length = len(self.num_channels)
        # 遍历分支
        for i in range(0, length):
            inchannel = self.num_channels[i]  # 得到每一个分支的通道数
            layer = []

            # 不是第一个分支，就需要进行通道数转换，匹配通道数
            if i != 0:
                layer.append(nn.Conv2d(inchannel, outchannel, kernel_size=1, bias=False))
                layer.append(nn.BatchNorm2d(outchannel, momentum=BN_MOMENTUM))
                layer.append(nn.ReLU())

            # 根据当前的index，也对应着离第一个分支的距离(index差)
            # 每一个距离，对应一个上采样，进行大小匹配
            for j in range(i):
                layer.append(nn.Upsample(scale_factor=2))

            layer = nn.Sequential(*layer)
            self.fuse_layers.append(layer)

    def forward(self, x1, x2, x3, x4):
        # 取出不同分支的输入
        # x1, x2, x3, x4 = inputs
        out = self.fuse_layers[0](x1)
        out = out + self.fuse_layers[1](x2)
        out = out + self.fuse_layers[2](x3)
        out = out + self.fuse_layers[3](x4)

        return out

class MSCM(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(MSCM, self).__init__()
        self.convert = nn.Conv2d(in_channel, out_channel, 1)
        self.branch1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=1, dilation=1), nn.ReLU(True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1, dilation=1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=2, dilation=2), nn.ReLU(True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 5, padding=2, dilation=1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=4, dilation=4), nn.ReLU(True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 7, padding=3, dilation=1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=6, dilation=6), nn.ReLU(True),
        )
        self.score = nn.Conv2d(out_channel*4, 1, 3, padding=1)

    def forward(self, x):
        x = self.convert(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)

        x = torch.cat((x1, x2, x3, x4), 1)
        x = self.score(x)

        return x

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

    def forward(self, x, y):
        a = torch.sigmoid(-y)
        x = self.convert(x)
        x = a.expand(-1, self.channel, -1, -1).mul(x)
        y = y + self.convs(x)
        return y

class mycon(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(mycon, self).__init__()
        self.convert = nn.Conv2d(in_channel, out_channel, 1)
        self.convs = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(out_channel, 1, 3, padding=1),
        )
        self.channel = out_channel

    # def forward(self, x, y):
    #     x = self.convert(x)
    #     y = y + self.convs(x)
    #     return y
    def forward(self, x):
        x = self.convert(x)
        x = self.convs(x)
        return x

class NLCDetection(nn.Module):
    def __init__(self, args):
        super(NLCDetection, self).__init__()

        self.crop_size = args['crop_size']

        FENet_cfg = get_hrnet_cfg()

        num_channels = FENet_cfg['STAGE4']['NUM_CHANNELS']

        feat1_num, feat2_num, feat3_num, feat4_num = num_channels

        # self.sobel_x1, self.sobel_y1 = SobelGenerator(feat1_num, feat1_num)
        # self.sobel_x4, self.sobel_y4 = SobelGenerator(feat4_num, feat4_num)
        #
        # self.epb = EPB(feat1_num, feat1_num, feat4_num, feat4_num)
        self.HRNet_fusion = HRNetFusion(num_channels)
        # self.HRNet_fusion = self.HRNet_fusion.to(device)
        # self.mscm = MSCM(feat1_num, feat1_num)
        self.mc = mycon(feat1_num, feat1_num)
        self.ra4 = RA(feat4_num, feat1_num)
        self.ra3 = RA(feat3_num, feat1_num)
        self.ra2 = RA(feat2_num, feat1_num)
        self.ra1 = RA(feat1_num, feat1_num)

    def forward(self, feat):
        """
            inputs :
                feat : a list contains features from s1, s2, s3, s4
            COCOLaMa:
                mask1: COCOLaMa mask ( B X 1 X H X W)
                pred_cls: COCOLaMa cls (B X 4)
        """

        s1, s2, s3, s4 = feat
        fusion = self.HRNet_fusion(s1.clone(), s2.clone(), s3.clone(), s4.clone())

        if s1.shape[2:] == self.crop_size:
            pass
        else:
            s1 = F.interpolate(s1, size=self.crop_size, mode='bilinear', align_corners=True)
            s2 = F.interpolate(s2, size=[i // 2 for i in self.crop_size], mode='bilinear', align_corners=True)
            s3 = F.interpolate(s3, size=[i // 4 for i in self.crop_size], mode='bilinear', align_corners=True)
            s4 = F.interpolate(s4, size=[i // 8 for i in self.crop_size], mode='bilinear', align_corners=True)

        # edge_prediction
        # s5 = run_sobel(self.sobel_x1, self.sobel_y1, s1)
        # s6 = run_sobel(self.sobel_x4, self.sobel_y4, s4)
        # edge_prediction = self.epb(s5, s6)

        # RA
        global_map = self.mc(fusion)
        mask5 = F.interpolate(global_map, size=s4.size()[2:], mode='bilinear', align_corners=True)

        m4 = self.ra4(s4, mask5)

        mask4 = F.interpolate(m4, size=s3.size()[2:], mode='bilinear', align_corners=True)
        m3 = self.ra3(s3, mask4)

        mask3 = F.interpolate(m3, size=s2.size()[2:], mode='bilinear', align_corners=True)
        m2 = self.ra2(s2, mask3)

        mask2 = F.interpolate(m2, size=s1.size()[2:], mode='bilinear', align_corners=True)
        m1 = self.ra1(s1, mask2)

        # show(m4)
        # show(m3)
        # show(m2)
        # show(m1)
        m1 = torch.sigmoid(m1)
        m2 = torch.sigmoid(m2)
        m3 = torch.sigmoid(m3)
        m4 = torch.sigmoid(m4)
        m5 = torch.sigmoid(global_map)
        return m1, m2, m3, m4, m5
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

