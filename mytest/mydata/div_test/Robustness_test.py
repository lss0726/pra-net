from PIL import Image
import cv2
import os
import random
import numpy as np
if __name__ == '__main__':
    indir = './Misf/fake'
    outdir = './MS_Mixed/fake'
    # scale_factor = 0.5
    # ksize = 15
    # mean = 0
    # sigma = 15
    # q = 95


    # scale_factor = random.uniform(50, 150)
    # ksize = random.randint(3, 15)
    # mean = 0
    # sigma = random.randint(3, 15)
    # q = random.randint(50, 95)
    lists = os.listdir(indir)
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    if not os.path.exists(outdir.replace('fake', 'mask')):
        os.makedirs(outdir.replace('fake', 'mask'))
    for i in lists:
        scale_factor = random.uniform(50, 150)
        ksize = random.randint(3, 15)
        if (ksize % 2 == 0):
            ksize = ksize - 1
        mean = 0
        sigma = random.randint(3, 15)
        q = random.randint(50, 95)

        path = os.path.join(indir, i)

        # 打开JPG图片
        # img = Image.open(path)
        # msk = Image.open(path.replace('fake', 'mask').replace('jpg', 'png'))
        # # 计算新的尺寸
        # width, height = img.size
        # new_width = int(width * scale_factor)
        # new_height = int(height * scale_factor)
        # new_size = (new_width, new_height)
        #
        # # 缩放图片
        # img_resized = img.resize(new_size, Image.LANCZOS)
        # msk_resized = msk.resize(new_size, Image.LANCZOS)
        # # 构造输出文件的路径
        # output_path = os.path.join(outdir, i)
        #
        # # 保存缩放后的图片
        # img_resized.save(output_path)
        # msk_resized.save(output_path.replace('fake', 'mask').replace('jpg', 'png'))
        # print(f'Resized and saved: {output_path}')

        image = cv2.imread(path)
        width = int(image.shape[1] * scale_factor / 100)
        height = int(image.shape[0] * scale_factor / 100)
        if (width % 8 != 0):
            width = width // 8 * 8
        width = int(width)
        height = width
        dim = (width, height)

        if (scale_factor < float(100)):
            resized_image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
        else:
            resized_image = cv2.resize(image, dim, interpolation=cv2.INTER_LINEAR)
        blurred_image = cv2.GaussianBlur(resized_image, (ksize, ksize), 0)
        gn = np.random.normal(mean, sigma, (height, width, 3))
        noisy_image = cv2.add(blurred_image, gn.astype(np.uint8))
        jpeg_quality = q

        # 编码图像为JPEG格式
        _, encoded_image = cv2.imencode('.jpg', noisy_image, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        # 解码JPEG图像
        decoded_image = cv2.imdecode(encoded_image, 1)

        output_path = os.path.join(outdir, i)
        # cv2.imwrite(output_path, blurred_image)
        # cv2.imwrite(output_path, noisy_image)
        cv2.imwrite(output_path, decoded_image)
        msk = cv2.imread(path.replace('fake', 'mask').replace('jpg', 'png'))
        if (scale_factor < 100):
            resized_msk = cv2.resize(msk, dim, interpolation=cv2.INTER_AREA)
        else:
            resized_msk = cv2.resize(msk, dim, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(output_path.replace('fake', 'mask').replace('jpg', 'png'), resized_msk)