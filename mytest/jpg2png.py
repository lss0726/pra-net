from PIL import Image
import os
if __name__ == '__main__':
    indir = './utils/ts'
    lists = os.listdir(indir)
    for i in lists:
        path = os.path.join(indir, i)
        # 打开JPG图片
        if '.jpg' in path:
            jpg_image = Image.open(path)
            # 转换图片格式并保存为PNG
            # 可以选择是否覆盖原图或者保存为新文件
            os.remove(path)
            jpg_image.save(path.replace('.jpg', '.png'), format='PNG')

            # 关闭图片对象
            jpg_image.close()