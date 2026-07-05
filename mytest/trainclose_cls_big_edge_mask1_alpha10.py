import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.utils import findLastCheckpoint, save_image, adjust_learning_rate

from models.seg_hrnet import get_seg_model
from models.seg_hrnet_config import get_hrnet_cfg
# from models.NLCDetection7 import NLCDetection
from models.NLCDetection_wo_MSEM import NLCDetection
from utils.config import get_pscc_args
from utils.load_big_tdata_edge import TrainData
from utils.load_big_tdata_edge import ValData
# from getfilter import BayarConv2d

# device = torch.device('cuda:0')
# device_ids = [0]

os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
device = torch.device("cuda")
device_ids = [0, 1]


def dice_coeff(pred, target):
    smooth = 1.
    num = pred.size(0)
    m1 = pred.view(num, -1)  # Flatten
    m2 = target.view(num, -1)  # Flatten
    intersection = (m1 * m2).sum()

    return 1 - (2. * intersection + smooth) / (m1.sum() + m2.sum() + smooth)


def train(args):
    # defind version
    version = "v4_edge_mask1_alpha10"
    # version = "v4_edge_mask1_alpha10_wo_MSEM"
    #
    # define backbone
    FENet_name = 'HRNet'
    FENet_cfg = get_hrnet_cfg()
    FENet = get_seg_model(FENet_cfg)

    # define localization head
    SegNet_name = 'NLCDetection'
    SegNet = NLCDetection(args)

    # load train data
    train_data_loader = DataLoader(TrainData(args), batch_size=args['train_bs'], shuffle=True, num_workers=8)

    FENet = FENet.to(device)
    SegNet = SegNet.to(device)

    # calculate parameters
    pytorch_total_params = 0

    feparams = sum(p.numel() for p in FENet.parameters() if p.requires_grad)
    pytorch_total_params += feparams
    print(f"fenet has {feparams}")

    segparams = sum(p.numel() for p in SegNet.parameters() if p.requires_grad)
    pytorch_total_params += segparams
    print(f"segnet has {segparams}")

    # params = list(FENet.parameters()) + list(SegNet.parameters()) + list(ClsNet.parameters())
    params = (list(FENet.parameters()) + list(SegNet.parameters()))
    optimizer = torch.optim.Adam(params, lr=args['learning_rate'])

    FENet = nn.DataParallel(FENet, device_ids=device_ids)
    SegNet = nn.DataParallel(SegNet, device_ids=device_ids)
    # ClsNet = nn.DataParallel(ClsNet, device_ids=device_ids)

    FENet_dir = './checkpoint/{}_checkpoint'.format(FENet_name)
    if not os.path.exists(FENet_dir):
        os.mkdir(FENet_dir)

    SegNet_dir = './checkpoint/{}_checkpoint'.format(SegNet_name)
    if not os.path.exists(SegNet_dir):
        os.mkdir(SegNet_dir)

    # load FENet weight
    try:
        FENet_weight_path = '{}/{}/{}.pth'.format(FENet_dir, version, FENet_name)
        FENet_state_dict = torch.load(FENet_weight_path, map_location='cuda:0')
        FENet.load_state_dict(FENet_state_dict)
        print('{} weight-loading succeeds: {}'.format(FENet_name, FENet_weight_path))
    except:
        print('{} weight-loading fails'.format(FENet_name))

    # load SegNet weight
    try:
        SegNet_weight_path = '{}/{}/{}.pth'.format(SegNet_dir, version, SegNet_name)
        SegNet_state_dict = torch.load(SegNet_weight_path, map_location='cuda:0')
        SegNet.load_state_dict(SegNet_state_dict)
        print('{} weight-loading succeeds: {}'.format(SegNet_name, SegNet_weight_path))
    except:
        print('{} weight-loading fails'.format(SegNet_name))

    # validation
    print('length of traindata: {}'.format(len(train_data_loader)))
    previous_score = validation(FENet, SegNet, args)
    print('previous_score {0:.4f}'.format(previous_score))

    # cross entropy loss
    authentic_ratio = args['train_ratio'][0]
    fake_ratio = 1 - authentic_ratio
    print('authentic_ratio: {}'.format(authentic_ratio), 'fake_ratio: {}'.format(fake_ratio))
    weights = [1. / authentic_ratio, 1. / fake_ratio]
    weights = torch.tensor(weights)
    CE_loss = nn.CrossEntropyLoss(weight=weights).to(device)
    BCE_loss_full = nn.BCELoss(reduction='none').to(device)

    initial_epoch = findLastCheckpoint(save_dir=SegNet_dir)
    if initial_epoch > 0:
        try:
            FENet_checkpoint = torch.load(
                '{0}/{1}_{2}.pth'.format(FENet_dir, FENet_name, initial_epoch))
            FENet.load_state_dict(FENet_checkpoint['model'])
            print("resuming FENet by loading epoch {}".format(initial_epoch))

            SegNet_checkpoint = torch.load(
                '{0}/{1}_{2}.pth'.format(SegNet_dir, SegNet_name, initial_epoch))
            SegNet.load_state_dict(SegNet_checkpoint['model'])
            print("resuming SegNet by loading epoch {}".format(initial_epoch))

        except:
            print('cannot load checkpoint on epoch {}'.format(initial_epoch))
            initial_epoch = 0
            print("resuming by loading epoch {}".format(initial_epoch))
    iters = 0
    logfile = './log_' + version + '.txt'
    with open(logfile, 'a+') as f:
        f.write(f'\nstart train now without clsnet, net version is {version}\n')
    for epoch in range(initial_epoch, args['num_epochs']):

        adjust_learning_rate(optimizer, epoch, args['lr_strategy'], args['lr_decay_step'])
        seg_total, seg_correct, seg_loss_sum = [0] * 3

        for batch_id, train_data in enumerate(train_data_loader):

            image, masks = train_data
            mask1, mask2, mask3, mask4, edge = masks

            # median-frequency class weighting
            mask1_balance = torch.ones_like(mask1)
            if (mask1 == 1).sum():
                mask1_balance[mask1 == 1] = 0.5 / ((mask1 == 1).sum().to(torch.float) / mask1.numel())
                mask1_balance[mask1 == 0] = 0.5 / ((mask1 == 0).sum().to(torch.float) / mask1.numel())
            else:
                print('Mask1 balance is not working!')

            mask2_balance = torch.ones_like(mask2)
            if (mask2 == 1).sum():
                mask2_balance[mask2 == 1] = 0.5 / ((mask2 == 1).sum().to(torch.float) / mask2.numel())
                mask2_balance[mask2 == 0] = 0.5 / ((mask2 == 0).sum().to(torch.float) / mask2.numel())
            else:
                print('Mask2 balance is not working!')

            mask3_balance = torch.ones_like(mask3)
            if (mask3 == 1).sum():
                mask3_balance[mask3 == 1] = 0.5 / ((mask3 == 1).sum().to(torch.float) / mask3.numel())
                mask3_balance[mask3 == 0] = 0.5 / ((mask3 == 0).sum().to(torch.float) / mask3.numel())
            else:
                print('Mask3 balance is not working!')

            mask4_balance = torch.ones_like(mask4)
            if (mask4 == 1).sum():
                mask4_balance[mask4 == 1] = 0.5 / ((mask4 == 1).sum().to(torch.float) / mask4.numel())
                mask4_balance[mask4 == 0] = 0.5 / ((mask4 == 0).sum().to(torch.float) / mask4.numel())
            else:
                print('Mask4 balance is not working!')

            image = image.to(device)
            mask1, mask2, mask3, mask4, edge = mask1.to(device), mask2.to(device), mask3.to(device), mask4.to(device), edge.to(device)
            mask1_balance, mask2_balance, mask3_balance, mask4_balance, = mask1_balance.to(device), mask2_balance.to(
                device), mask3_balance.to(device), mask4_balance.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # feature extraction network
            FENet.train()
            feat = FENet(image)
            SegNet.train()
            [pred_mask1, pred_mask2, pred_mask3, pred_mask4, pred_mask5] = SegNet(feat)
            pred_edge = pred_mask1 * edge
            ground_edge = mask1 * edge
            pred_mask1, pred_mask2, pred_mask3, pred_mask4,pred_mask5 = pred_mask1.squeeze(dim=1), pred_mask2.squeeze(
                dim=1), pred_mask3.squeeze(dim=1), pred_mask4.squeeze(dim=1), pred_mask5.squeeze(dim=1)

            # print(pred_mask1.min(), pred_mask1.max())
            # print(pred_mask2.min(), pred_mask2.max())
            # print(pred_mask3.min(), pred_mask3.max())
            # print(pred_mask4.min(), pred_mask4.max())
            # print(pred_mask5.shape, mask1.shape)
            # print(pred_mask1.shape, mask1.shape)

            mask1_loss = torch.mean(BCE_loss_full(pred_mask1, mask1) * mask1_balance)
            mask2_loss = torch.mean(BCE_loss_full(pred_mask2, mask2) * mask2_balance)
            mask3_loss = torch.mean(BCE_loss_full(pred_mask3, mask3) * mask3_balance)
            mask4_loss = torch.mean(BCE_loss_full(pred_mask4, mask4) * mask4_balance)
            mask5_loss = torch.mean(BCE_loss_full(pred_mask5, mask1) * mask1_balance)


            seg_loss = mask1_loss + mask2_loss + mask3_loss + mask4_loss + mask5_loss + 10 * dice_coeff(pred_edge, ground_edge)

            loss = seg_loss
            loss.backward()
            optimizer.step()

            # localization
            binary_mask1 = torch.zeros_like(pred_mask1)
            binary_mask1[pred_mask1 > 0.5] = 1
            binary_mask1[pred_mask1 <= 0.5] = 0

            seg_correct += (binary_mask1 == mask1).sum().item()
            seg_total += int(torch.ones_like(mask1).sum().item())

            # print statistics
            seg_loss_sum += seg_loss.item()

            if batch_id % 100 == 99:
                print(
                    '[{0}, {1}] batch_loc_acc: [{2}/{3}] {4:.2f}, seg_loss: {5:.4f};'
                    .format(epoch + 1, batch_id + 1, seg_correct, seg_total,
                                               seg_correct / seg_total * 100,
                                               seg_loss_sum / 100))
                with open(logfile, 'a+') as f:
                    f.write(
                        '[{0}, {1}] batch_loc_acc: [{2}/{3}] {4:.2f}, seg_loss: {5:.4f};\n'
                    .format(epoch + 1, batch_id + 1, seg_correct, seg_total,
                                               seg_correct / seg_total * 100,
                                               seg_loss_sum / 100))
                seg_total, seg_correct, seg_loss_sum = [0] * 3
                iters += 1

        if epoch % 1 == 0:

            current_score = validation(FENet, SegNet, args)
            print('current_score: {0:.4f}'.format(current_score))

            if current_score >= previous_score:
                torch.save(FENet.state_dict(), '{0}/{1}/{2}.pth'.format(FENet_dir, version, FENet_name))
                torch.save(SegNet.state_dict(), '{0}/{1}/{2}.pth'.format(SegNet_dir, version, SegNet_name))
                previous_score = current_score


def validation(FENet, SegNet, args):
    val_data_loader = DataLoader(ValData(args), batch_size=args['val_bs'], shuffle=False, num_workers=8)
    seg_correct, seg_total  = [0] * 2

    for batch_id, val_data in enumerate(val_data_loader):
        image, mask, name = val_data

        image = image.to(device)
        mask = mask.to(device)

        with torch.no_grad():

            # feature extraction network
            FENet.eval()
            feat = FENet(image)

            # localization network
            SegNet.eval()
            pred_mask = SegNet(feat)[0]

        if pred_mask.shape != mask.shape:
            pred_mask = F.interpolate(pred_mask, size=(mask.size(1), mask.size(2)), mode='bilinear', align_corners=True)

        binary_mask1 = torch.zeros_like(pred_mask)
        binary_mask1[pred_mask > 0.5] = 1
        binary_mask1[pred_mask <= 0.5] = 0

        seg_correct += (binary_mask1 == mask).sum().item()
        seg_total += int(torch.ones_like(mask).sum().item())
        if args['save_tag']:
            save_image(pred_mask, name, 'mask')
    return seg_correct / seg_total


if __name__ == '__main__':
    args = get_pscc_args()
    train(args)
