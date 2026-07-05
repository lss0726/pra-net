import os
import random

import numpy as np
import torch.utils.data as data
import torch
import imageio


class TestData(data.Dataset):
    def __init__(self, args):
        super(TestData, self).__init__()

        ddir = './mydata/IMD_fake/'
        # ddir = './mydata/forged/'
        # ddir = './sample'
        now = os.listdir(ddir)
        names = random.sample(now, 1000)
        with open('random_test_1.txt', 'w') as file:
            for string in names:
                file.write(string + "\n")
        # authentic_names = [os.path.join(ddir, name) for name in names if 'authentic' in name]
        # authentic_class = [0] * len(authentic_names)
        #
        # fake_names = [os.path.join(ddir, name) for name in names if 'authentic' not in name and '.png' not in name]
        # # fake_class = [1] * len(fake_names)
        # # fake_names = [os.path.join(ddir, name) for name in names if 'authentic' not in name and '_mask' not in name]
        # fake_class = [1] * len(fake_names)
        self.image_names = [os.path.join(ddir, name) for name in names]

    def rgba2rgb(self, rgba, background=(255, 255, 255)):
        row, col, ch = rgba.shape

        rgb = np.zeros((row, col, 3), dtype='float32')
        r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]

        a = np.asarray(a, dtype='float32') / 255.0

        R, G, B = background

        rgb[:, :, 0] = r * a + (1.0 - a) * R
        rgb[:, :, 1] = g * a + (1.0 - a) * G
        rgb[:, :, 2] = b * a + (1.0 - a) * B

        return np.asarray(rgb, dtype='uint8')

    def get_item(self, index):
        image_name = self.image_names[index]
        image = imageio.imread(image_name)

        if image.shape[-1] == 4:
            image = self.rgba2rgb(image)

        # im_height, im_width, im_channel = image.shape
        image = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1)

        mask = imageio.imread(image_name.replace('.jpg', '_mask.jpg').replace('fake', 'mask'))
        # mask = imageio.imread(image_name.replace('.png', '_mask.png').replace('fake', 'mask'))
        # H = 256
        # W = 256
        # mask = np.zeros([256, 256, 1])
        # mask[np.random.randint(5, H-5), np.random.randint(5, W-5), 0] = 255
        if mask.mean() == 0:
            mask[123][123] = 255
        mask = torch.from_numpy(mask.astype(np.float32) / 255)
        if mask.dim() == 3:
            mask = mask[: , : , 0]

        return image, mask, image_name

    def __getitem__(self, index):
        res = self.get_item(index)
        return res

    def __len__(self):
        return len(self.image_names)
