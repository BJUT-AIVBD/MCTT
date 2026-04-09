

import torch

from mmdet.core.bbox.match_costs.builder import MATCH_COST

from mmdet3d.core.bbox.iou_calculators.iou3d_calculator import bbox_overlaps_3d


@MATCH_COST.register_module()

class BBox3DL1Cost(object):


    def __init__(self, weight=1.):

        self.weight = weight


    def __call__(self, bbox_pred, gt_bboxes):


        bbox_cost = torch.cdist(bbox_pred, gt_bboxes, p=1)

        return bbox_cost * self.weight


@MATCH_COST.register_module()

class GIoU3DCost(object):


    def __init__(self, weight=1.):

        self.weight = weight


    def __call__(self, bboxes, gt_bboxes):


        bboxes = bboxes.clone()

        gt_bboxes = gt_bboxes.clone()


        return 0.0

        return giou_loss * self.weight


@MATCH_COST.register_module()

class FocalLossCost2:


    def __init__(self, weight=1., alpha=0.25, gamma=2, eps=1e-12):

        self.weight = weight

        self.alpha = alpha

        self.gamma = gamma

        self.eps = eps


    def __call__(self, cls_pred, gt_labels):


        cls_pred = cls_pred.sigmoid()

        neg_cost = -(1 - cls_pred + self.eps).log() * (

            1 - self.alpha) * cls_pred.pow(self.gamma)

        pos_cost = -(cls_pred + self.eps).log() * self.alpha * (

            1 - cls_pred).pow(self.gamma)

        if len(cls_pred.size()) > len(gt_labels.size()):

            cls_cost = pos_cost[:, gt_labels] - neg_cost[:, gt_labels]

        else:

            cls_cost = pos_cost @ gt_labels.T - neg_cost @ gt_labels.T

        return cls_cost * self.weight
