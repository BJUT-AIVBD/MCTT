

import copy


import torch

import torch.nn as nn

import torch.nn.functional as F

from mmcv.cnn import Linear

from mmcv.cnn import Linear, bias_init_with_prob, constant_init

from torch.nn.init import normal_


from mmdet.models.utils.transformer import inverse_sigmoid

from mmdet.models import HEADS

from mmcv.runner import force_fp32, auto_fp16

from mmcv.cnn import Linear, build_activation_layer

from mmcv.cnn.bricks.transformer import build_positional_encoding

from mmdet.models.utils import build_transformer


@HEADS.register_module()

class DETR3DAssoTrackingHead(nn.Module):


    def __init__(self,

                 num_classes,

                 in_channels,

                 num_reg_fcs=2,

                 num_cams=6,

                 num_feature_levels=4,

                 transformer=None,

                 pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],

                 positional_encoding=dict(

                     type='SinePositionalEncoding',

                     num_feats=128,

                     normalize=True,

                     offset=-0.5),

                 num_cls_fcs=2,

                 test_cfg=dict(max_per_img=100),

                 init_cfg=None,

                 **kwargs):


        super(DETR3DAssoTrackingHead, self).__init__()


        if 'code_size' in kwargs:

            self.code_size = kwargs['code_size']

        else:


            self.code_size = [6, 2, 2, 1]


        self.pc_range = pc_range


        self.test_cfg = test_cfg

        self.in_channels = in_channels

        self.num_classes = num_classes

        self.cls_out_channels = num_classes

        self.num_cls_fcs = num_cls_fcs - 1

        self.num_reg_fcs = num_reg_fcs


        self.act_cfg = transformer.get('act_cfg',

                                       dict(type='ReLU', inplace=True))

        self.activate = build_activation_layer(self.act_cfg)

        self.positional_encoding = build_positional_encoding(

            positional_encoding)

        self.transformer = build_transformer(transformer)

        self.embed_dims = self.transformer.embed_dims

        self.num_feature_levels = num_feature_levels

        self.num_cams = num_cams

        self._init_layers()

        self._init_asso_heads()


    def _init_layers(self):


        cls_branch = []

        for _ in range(self.num_reg_fcs):

            cls_branch.append(Linear(self.embed_dims, self.embed_dims))


            cls_branch.append(nn.LayerNorm(self.embed_dims))

            cls_branch.append(nn.ReLU(inplace=True))

        cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))

        fc_cls = nn.Sequential(*cls_branch)


        reg_branch = []

        for _ in range(self.num_reg_fcs):

            reg_branch.append(Linear(self.embed_dims, self.embed_dims))


            reg_branch.append(nn.ReLU())

        reg_branch.append(Linear(self.embed_dims, self.code_size[0]))

        reg_branch = nn.Sequential(*reg_branch)


        direction_branch = []

        for _ in range(self.num_reg_fcs):

            direction_branch.append(Linear(self.embed_dims, self.embed_dims))


            direction_branch.append(nn.ReLU())

        direction_branch.append(Linear(self.embed_dims, self.code_size[1]))

        direction_branch = nn.Sequential(*direction_branch)


        velo_branch = []

        for _ in range(self.num_reg_fcs):

            velo_branch.append(Linear(self.embed_dims, self.embed_dims))


            velo_branch.append(nn.ReLU())

        velo_branch.append(Linear(self.embed_dims, self.code_size[2]))

        velo_branch = nn.Sequential(*velo_branch)


        def _get_clones(module, N):

            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


        num_pred = self.transformer.decoder.num_layers


        self.cls_branches = _get_clones(fc_cls, num_pred)

        self.reg_branches = _get_clones(reg_branch, num_pred)

        self.direction_branches = _get_clones(direction_branch, num_pred)

        self.velo_branches = _get_clones(velo_branch, num_pred)


        self.level_embeds = nn.Parameter(

            torch.Tensor(self.num_feature_levels, self.embed_dims))

        self.cam_embeds = nn.Parameter(

            torch.Tensor(self.num_cams, self.embed_dims))


    def _init_asso_heads(self):

        asso_branch = []

        for _ in range(self.num_reg_fcs):

            asso_branch.append(Linear(self.embed_dims, self.embed_dims))

            asso_branch.append(nn.LayerNorm(self.embed_dims))

            asso_branch.append(nn.ReLU(inplace=True))

        asso_branch.append(Linear(self.embed_dims, 1))

        fc_asso = nn.Sequential(*asso_branch)


        def _get_clones(module, N):

            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


        num_pred = self.transformer.decoder.num_layers

        self.asso_branches = _get_clones(fc_asso, num_pred)


    def init_weights(self):


        self.transformer.init_weights()

        normal_(self.level_embeds)

        normal_(self.cam_embeds)


        bias_init = bias_init_with_prob(0.01)

        for m in self.cls_branches:

            nn.init.constant_(m[-1].bias, bias_init)


    def forward(self, mlvl_feats, radar_feats,

                query_embeds, ref_points, ref_size, img_metas, track_mask, **kwargs):


        batch_size = mlvl_feats[0].size(0)


        input_img_h, input_img_w = img_metas[0]['input_shape'][0]

        img_masks = mlvl_feats[0].new_ones(

            (batch_size, input_img_h, input_img_w))

        for img_id in range(batch_size):


            img_h, img_w, _ = img_metas[img_id]['img_shape'][0]

            img_masks[img_id, :img_h, :img_w] = 0


        for i, feat in enumerate(mlvl_feats):

            B, N, C, H, W = feat.size()

            mlvl_masks = F.interpolate(

                img_masks[None], size=feat.shape[-2:]).to(torch.bool).squeeze(0)


            pos_enc = self.positional_encoding(mlvl_masks)

            pos_enc = pos_enc.unsqueeze(dim=1).repeat(1, N, 1, 1, 1)


            lvl_enc = self.level_embeds[i].view(1, 1, -1, 1, 1)

            cam_enc = self.cam_embeds.view(1, N, C, 1, 1)


            pos_enc = pos_enc + lvl_enc + cam_enc

            mlvl_feats[i] = feat + pos_enc


        hs, inter_references, inter_box_sizes, inter_edge_index, inter_edge_attr = self.transformer(

            mlvl_feats,

            query_embeds,

            ref_points,

            ref_size,

            reg_branches=self.reg_branches,

            cls_branches=self.cls_branches,

            direction_branches=self.direction_branches,

            velo_branches=self.velo_branches,

            img_metas=img_metas,

            radar_feats=radar_feats,

            pc_range=self.pc_range,

            track_mask=track_mask,

            **kwargs,

        )


        hs = hs.permute(0, 2, 1, 3)

        outputs_classes = []

        outputs_coords = []

        output_affinities = []


        for lvl in range(hs.shape[0]):

            if lvl == 0:

                reference = ref_points.sigmoid()

                ref_size_base = ref_size

            else:

                reference = inter_references[lvl - 1]

                ref_size_base = inter_box_sizes[lvl - 1]

            reference = inverse_sigmoid(reference)

            outputs_class = self.cls_branches[lvl](hs[lvl])


            xywlzh = self.reg_branches[lvl](hs[lvl])

            direction_pred = self.direction_branches[lvl](hs[lvl])

            velo_pred = self.velo_branches[lvl](hs[lvl])


            assert reference.shape[-1] == 3

            xywlzh[..., 0:2] += reference[..., 0:2]

            xywlzh[..., 0:2] = xywlzh[..., 0:2].sigmoid()

            xywlzh[..., 4:5] += reference[..., 2:3]

            xywlzh[..., 4:5] = xywlzh[..., 4:5].sigmoid()

            last_ref_points = torch.cat(

                [xywlzh[..., 0:2], xywlzh[..., 4:5]], dim=-1,

            )

            xywlzh[..., 0:1] = (xywlzh[..., 0:1] *

                                (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])

            xywlzh[..., 1:2] = (xywlzh[..., 1:2] *

                                (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])

            xywlzh[..., 4:5] = (xywlzh[..., 4:5] *

                                (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])


            xywlzh[..., 2:4] = xywlzh[..., 2:4] + ref_size_base[..., 0:2]

            xywlzh[..., 5:6] = xywlzh[..., 5:6] + ref_size_base[..., 2:3]


            bbox_pred = torch.cat(

                [xywlzh, direction_pred, velo_pred], dim=2)


            outputs_classes.append(outputs_class)

            outputs_coords.append(bbox_pred)


            if track_mask is not None:

                outputs_affinity = self.asso_branches[lvl](inter_edge_attr[lvl])

                output_affinities.append(outputs_affinity)


        outputs_classes = torch.stack(outputs_classes)

        outputs_coords = torch.stack(outputs_coords)


        last_ref_points = inverse_sigmoid(last_ref_points)


        last_query_feats = hs[-1]


        return outputs_classes, outputs_coords, output_affinities, inter_edge_index, \
            last_query_feats, last_ref_points


@HEADS.register_module()

class MaskedDETR3DAssoTrackingHead(DETR3DAssoTrackingHead):


    def forward(self, mlvl_feats, radar_feats,

                query_embeds, ref_points, ref_size, scene_query_embed, img_metas, track_mask, **kwargs):


        batch_size = mlvl_feats[0].size(0)


        input_img_h, input_img_w = img_metas[0]['input_shape'][0]

        img_masks = mlvl_feats[0].new_ones(

            (batch_size, input_img_h, input_img_w))

        for img_id in range(batch_size):


            img_h, img_w, _ = img_metas[img_id]['img_shape'][0]

            img_masks[img_id, :img_h, :img_w] = 0


        for i, feat in enumerate(mlvl_feats):

            B, N, C, H, W = feat.size()

            mlvl_masks = F.interpolate(

                img_masks[None], size=feat.shape[-2:]).to(torch.bool).squeeze(0)


            pos_enc = self.positional_encoding(mlvl_masks)

            pos_enc = pos_enc.unsqueeze(dim=1).repeat(1, N, 1, 1, 1)


            lvl_enc = self.level_embeds[i].view(1, 1, -1, 1, 1)

            cam_enc = self.cam_embeds.view(1, N, C, 1, 1)


            pos_enc = pos_enc + lvl_enc + cam_enc

            mlvl_feats[i] = feat + pos_enc


        hs, inter_references, inter_box_sizes, inter_scene_query, inter_edge_index, inter_edge_attr = self.transformer(

            mlvl_feats,

            query_embeds,

            ref_points,

            ref_size,

            scene_query_embed,

            reg_branches=self.reg_branches,

            cls_branches=self.cls_branches,

            direction_branches=self.direction_branches,

            velo_branches=self.velo_branches,

            img_metas=img_metas,

            radar_feats=radar_feats,

            pc_range=self.pc_range,

            track_mask=track_mask,

            **kwargs,

        )


        hs = hs.permute(0, 2, 1, 3)

        outputs_classes = []

        outputs_coords = []

        output_affinities = []


        for lvl in range(hs.shape[0]):

            if lvl == 0:

                reference = ref_points.sigmoid()

                ref_size_base = ref_size

            else:

                reference = inter_references[lvl - 1]

                ref_size_base = inter_box_sizes[lvl - 1]

            reference = inverse_sigmoid(reference)

            outputs_class = self.cls_branches[lvl](hs[lvl])


            xywlzh = self.reg_branches[lvl](hs[lvl])

            direction_pred = self.direction_branches[lvl](hs[lvl])

            velo_pred = self.velo_branches[lvl](hs[lvl])


            assert reference.shape[-1] == 3

            xywlzh[..., 0:2] += reference[..., 0:2]

            xywlzh[..., 0:2] = xywlzh[..., 0:2].sigmoid()

            xywlzh[..., 4:5] += reference[..., 2:3]

            xywlzh[..., 4:5] = xywlzh[..., 4:5].sigmoid()

            last_ref_points = torch.cat(

                [xywlzh[..., 0:2], xywlzh[..., 4:5]], dim=-1,

            )

            xywlzh[..., 0:1] = (xywlzh[..., 0:1] *

                                (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])

            xywlzh[..., 1:2] = (xywlzh[..., 1:2] *

                                (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])

            xywlzh[..., 4:5] = (xywlzh[..., 4:5] *

                                (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])


            xywlzh[..., 2:4] = xywlzh[..., 2:4] + ref_size_base[..., 0:2]

            xywlzh[..., 5:6] = xywlzh[..., 5:6] + ref_size_base[..., 2:3]


            bbox_pred = torch.cat(

                [xywlzh, direction_pred, velo_pred], dim=2)


            outputs_classes.append(outputs_class)

            outputs_coords.append(bbox_pred)


            if track_mask is not None:

                outputs_affinity = self.asso_branches[lvl](inter_edge_attr[lvl])

                output_affinities.append(outputs_affinity)


        outputs_classes = torch.stack(outputs_classes)

        outputs_coords = torch.stack(outputs_coords)


        last_ref_points = inverse_sigmoid(last_ref_points)


        last_query_feats = hs[-1]

        last_scene_query = inter_scene_query[-1]


        return outputs_classes, outputs_coords, output_affinities, inter_edge_index, \
            last_query_feats, last_ref_points, last_scene_query
