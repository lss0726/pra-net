import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.utils import save_image
from models.seg_hrnet import get_seg_model
from models.seg_hrnet_config import get_hrnet_cfg
from utils.config import get_pscc_args
from models.NLCDetection4 import NLCDetection
from models.detection_head import DetectionHead
from utils.load_big_vdata import TestData
from utils.metrics import computeLocalizationMetrics
from sklearn.metrics import roc_auc_score, f1_score, roc_curve

device_ids = [Id for Id in range(torch.cuda.device_count())]
device = torch.device('cuda:0')


def load_network_weight(net, checkpoint_dir, name):
    weight_path = '{}/{}.pth'.format(checkpoint_dir, name)
    net_state_dict = torch.load(weight_path, map_location='cuda:0')
    net.load_state_dict(net_state_dict)
    print('{} weight-loading succeeds'.format(name))


def test(args):
    version = "v4b"
    # define backbone
    FENet_name = 'HRNet'
    FENet_cfg = get_hrnet_cfg()
    FENet = get_seg_model(FENet_cfg)
    # print(FENet)

    # define localization head
    SegNet_name = 'NLCDetection'
    SegNet = NLCDetection(args)

    # define detection head
    ClsNet_name = 'DetectionHead'
    ClsNet = DetectionHead(args)

    FENet_checkpoint_dir = './checkpoint/{}_checkpoint/{}'.format(FENet_name, version)
    SegNet_checkpoint_dir = './checkpoint/{}_checkpoint/{}'.format(SegNet_name, version)
    ClsNet_checkpoint_dir = './checkpoint/{}_checkpoint/{}'.format(ClsNet_name, version)

    # load FENet weight
    FENet = FENet.to(device)
    FENet = nn.DataParallel(FENet, device_ids=device_ids)
    load_network_weight(FENet, FENet_checkpoint_dir, FENet_name)

    # load SegNet weight
    SegNet = SegNet.to(device)
    SegNet = nn.DataParallel(SegNet, device_ids=device_ids)
    load_network_weight(SegNet, SegNet_checkpoint_dir, SegNet_name)

    # load ClsNet weight
    ClsNet = ClsNet.to(device)
    ClsNet = nn.DataParallel(ClsNet, device_ids=device_ids)
    load_network_weight(ClsNet, ClsNet_checkpoint_dir, ClsNet_name)

    test_data_loader = DataLoader(TestData(args), batch_size=1, shuffle=False,
                                  num_workers=8)

    auc_list = []
    f1_list1 = []
    f1_list2 = []
    for batch_id, test_data in enumerate(test_data_loader):

        image, ground_mask, cls, name = test_data
        image = image.to(device)
        ground_mask = ground_mask.to(device)

        with torch.no_grad():
            pytorch_total_params = 0
            # backbone network
            FENet.eval()
            feat = FENet(image)
            feparams = sum(p.numel() for p in FENet.parameters() if p.requires_grad)
            pytorch_total_params = pytorch_total_params + feparams
            print(f"fenet has {feparams}")
            # localization head
            SegNet.eval()
            res = SegNet(feat)
            segparams = sum(p.numel() for p in SegNet.parameters() if p.requires_grad)
            pytorch_total_params = pytorch_total_params + segparams
            print(f"segnet has {segparams}")
            pred_mask = res[0]

            pred_mask = F.interpolate(pred_mask, size=(image.size(2), image.size(3)), mode='bilinear',
                                      align_corners=True)
            # edge_pre = res[4]

            # edge_pre = F.interpolate(edge_pre, size=(image.size(2), image.size(3)), mode='bilinear',
            #                           align_corners=True)

            # classification head
            ClsNet.eval()
            pred_logit = ClsNet(feat)
            clsparams = sum(p.numel() for p in ClsNet.parameters() if p.requires_grad)
            pytorch_total_params = pytorch_total_params + clsparams
            print(f"clsnet has {clsparams}")
            print(f"total parameters is {pytorch_total_params}!")
        # ce
        sm = nn.Softmax(dim=1)
        pred_logit = sm(pred_logit)
        _, binary_cls = torch.max(pred_logit, 1)

        pred_tag = 'forged' if binary_cls.item() == 1 else 'authentic'

        if args.save_tag:
            save_image(pred_mask, name, 'mask')
            # save_image(edge_pre, name, 'edge')
        # print(pred_mask)
        print_name = name[0].split('/')[-1].split('.')[0]

        print(f'The image {print_name} is {pred_tag}')

        print(ground_mask.shape)
        ground_mask = ground_mask.cpu().numpy().flatten()
        pred_mask = pred_mask.cpu().numpy().flatten()
        # print(ground_mask.dtype)
        # calculate eer and f1
        f1_best, f1_th = computeLocalizationMetrics(pred_mask, ground_mask)
        # assert pred_mask.min() >= 0
        # assert pred_mask.max() <= 1
        # assert ground_mask.min() >= 0
        # assert ground_mask.max() <= 1

        f1_list1.append(f1_best)
        f1_list2.append(f1_th)
        # calculate auc
        auc = roc_auc_score(ground_mask, pred_mask)
        auc_list.append(auc)

    average_auc = np.mean(auc_list)
    average_f1_score_best = np.mean(f1_list1)
    average_f1_score_fix = np.mean(f1_list2)
    #
    print(f'the avg_auc is {average_auc} the avg_f1-score_best is {average_f1_score_best} the avg_f1-score_fix is {average_f1_score_fix}')

if __name__ == '__main__':
    args = get_pscc_args()
    test(args)
