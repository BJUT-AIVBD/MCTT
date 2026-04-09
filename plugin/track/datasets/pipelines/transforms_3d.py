

import numpy as np

import mmcv

from mmcv import is_tuple_of

from mmcv.utils import build_from_cfg


from mmdet3d.core import VoxelGenerator

from mmdet3d.core.bbox import box_np_ops

from mmdet.datasets.builder import PIPELINES

from mmdet.datasets.pipelines import RandomFlip


import torch

from PIL import Image


@PIPELINES.register_module()

class LoadMultiViewImageFromFilesCustom(object):


    def __init__(self, to_float32=False, color_type='unchanged'):

        self.to_float32 = to_float32

        self.color_type = color_type


    def __call__(self, results):


        filename = results['img_filename']

        img = [mmcv.imread(name, self.color_type) for name in filename]

        if self.to_float32:

            img = [i.astype(np.float32) for i in img]

        results['filename'] = filename

        results['img'] = img

        results['img_shape'] = [i.shape for i in img]

        results['ori_shape'] = [i.shape for i in img]


        results['pad_shape'] = [i.shape for i in img]

        results['scale_factor'] = 1.0

        num_channels = 1 if len(img[0].shape) < 3 else img[0].shape[2]

        results['img_norm_cfg'] = dict(

            mean=np.zeros(num_channels, dtype=np.float32),

            std=np.ones(num_channels, dtype=np.float32),

            to_rgb=False)

        results['img_fields'] = ['img']

        return results


    def __repr__(self):


        return f'{self.__class__.__name__} (to_float32={self.to_float32}, ' \
            f"color_type='{self.color_type}')"


@PIPELINES.register_module()

class Normalize3D(object):


    def __init__(self, mean, std, to_rgb=True):

        self.mean = np.array(mean, dtype=np.float32)

        self.std = np.array(std, dtype=np.float32)

        self.to_rgb = to_rgb


    def __call__(self, results):


        for key in results.get('img_fields', ['img']):

            results[key] = [mmcv.imnormalize(

                img, self.mean, self.std, self.to_rgb) for img in results[key]]

        results['img_norm_cfg'] = dict(

            mean=self.mean, std=self.std, to_rgb=self.to_rgb)

        return results


    def __repr__(self):

        repr_str = self.__class__.__name__

        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'

        return repr_str


@PIPELINES.register_module()

class Pad3D(object):


    def __init__(self, size=None, size_divisor=None, pad_val=0):

        self.size = size

        self.size_divisor = size_divisor

        self.pad_val = pad_val


        assert size is not None or size_divisor is not None

        assert size is None or size_divisor is None


    def _pad_img(self, results):


        for key in results.get('img_fields', ['img']):

            if self.size is not None:

                padded_img = mmcv.impad(

                    results[key], shape=self.size, pad_val=self.pad_val)

            elif self.size_divisor is not None:

                padded_img = [mmcv.impad_to_multiple(

                    img, self.size_divisor, pad_val=self.pad_val) for img in results[key]]

            results[key] = padded_img

        results['img_shape'] = [img.shape for img in padded_img]

        results['img_fixed_size'] = self.size

        results['img_size_divisor'] = self.size_divisor


    def _pad_masks(self, results):


        pad_shape = results['pad_shape'][:2]

        for key in results.get('mask_fields', []):

            results[key] = results[key].pad(pad_shape, pad_val=self.pad_val)


    def _pad_seg(self, results):


        for key in results.get('seg_fields', []):

            results[key] = mmcv.impad(

                results[key], shape=results['pad_shape'][:2])


    def __call__(self, results):


        self._pad_img(results)

        self._pad_masks(results)

        self._pad_seg(results)

        return results


    def __repr__(self):

        repr_str = self.__class__.__name__

        repr_str += f'(size={self.size}, '

        repr_str += f'size_divisor={self.size_divisor}, '

        repr_str += f'pad_val={self.pad_val})'

        return repr_str
