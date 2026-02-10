import numpy as np
import cv2


class Montage(object):
    """
    示例：

    plt.figure()
    montage = Montage((2500, 1600), (2, 3))
    plt.imshow(montage.montage(list_of_images))
    plt.grid(False)
    plt.tight_layout(0)
    plt.axis('off')
    """

    def __init__(self, montage_size, nm=None):
        """
        初始化 montage（拼图）对象。

        :param montage_size: 拼图输出尺寸（像素），(w, h)
        :type montage_size: tuple
        :param nm: 横向/纵向网格数量 (n, m)
        :type nm: tuple
        """
        self.montage_size = np.array(montage_size)
        if nm is None:
            self.nm = None
            self.cell_size = None
        else:
            self.nm = np.array(nm, dtype=int)
            self.cell_size = self.montage_size / self.nm
        self.shape = None
        self.sizes = None

    def __adjust_image_size__(self, img_size):
        """
        计算单张图片缩放后的尺寸，使其能放入拼图单元格中。
        """
        ratio = img_size[0] / float(img_size[1])
        sizes_ratio = self.cell_size.astype(float) / img_size
        if sizes_ratio[0] < sizes_ratio[1]:
            # horizontally tight
            dst_size = [self.cell_size[0], self.cell_size[0] / ratio]
        else:
            # vertically tight
            dst_size = [self.cell_size[1] * ratio, self.cell_size[1]]
        return np.round(dst_size).astype(int)

    def montage(self, images):
        """
        将多张图片拼成 montage（拼图）。

        :param images: 图片列表，最多 n*m 张
        :type images: list of array-like images
        :return: 拼图图像
        :rtype: array-like
        """
        if not self.sizes:
            self.sizes = [
                self.__adjust_image_size__(img.shape[:2][::-1]) for img in images
            ]
        if not self.shape:
            if images[0].ndim == 2:
                self.shape = tuple(self.montage_size[::-1])
            else:
                self.shape = tuple(self.montage_size[::-1]) + (3,)

        images_resized = [
            cv2.resize(f, (tuple(np.round(s).astype(int))))
            for f, s in zip(images, self.sizes)
        ]
        out = np.zeros(self.shape, dtype=np.uint8)
        for i in range(len(images)):
            x = int(i % self.nm[0]) * int(self.cell_size[0])
            y = int(i / self.nm[0]) * int(self.cell_size[1])
            imgw, imgh = self.sizes[i]
            out[y:y + imgh, x:x + imgw] = images_resized[i]
        return out
