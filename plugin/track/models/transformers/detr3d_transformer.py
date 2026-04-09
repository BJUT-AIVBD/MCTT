

import copy

import torch

import torch.nn as nn

from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence

from mmcv.runner.base_module import BaseModule, ModuleList


from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER_SEQUENCE, TRANSFORMER_LAYER

from mmcv.cnn.bricks.transformer import TransformerLayerSequence

from mmdet.models.utils.transformer import DetrTransformerDecoderLayer

from mmdet.models.utils.builder import TRANSFORMER

from mmdet.models.utils.transformer import inverse_sigmoid


from plugin.track.core.bbox.util import denormalize_bbox

from plugin.track.models.attentions.association_network import ASSO_NET


@TRANSFORMER.register_module()

class DETR3DAssoTrackingTransformer(BaseModule):


    def __init__(self,

                 num_feature_levels=4,

                 num_cams=6,

                 decoder=None,

                 reference_points_aug=False,

                 **kwargs):

        super(DETR3DAssoTrackingTransformer, self).__init__(**kwargs)

        self.decoder = build_transformer_layer_sequence(decoder)

        self.embed_dims = self.decoder.embed_dims

        self.num_feature_levels = num_feature_levels

        self.num_cams = num_cams

        self.reference_points_aug = reference_points_aug

        self.init_layers()


    def init_layers(self):


        pass


    def init_weights(self):


        for p in self.parameters():

            if p.dim() > 1:

                nn.init.xavier_uniform_(p)


    def forward(self,

                mlvl_feats,

                query_embed,

                reference_points,

                ref_size,

                reg_branches=None,

                cls_branches=None,

                direction_branches=None,

                velo_branches=None,

                pc_range=None,

                track_mask=None,

                **kwargs):


        assert query_embed is not None

        bs = mlvl_feats[0].size(0)

        query_pos, query = torch.split(query_embed, self.embed_dims, dim=1)

        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)

        query = query.unsqueeze(0).expand(bs, -1, -1)

        reference_points = reference_points.unsqueeze(dim=0).expand(bs, -1, -1)

        ref_size = ref_size.unsqueeze(dim=0).expand(bs, -1, -1)


        if self.training and self.reference_points_aug:

            reference_points = reference_points + \
                torch.randn_like(reference_points)

        reference_points = reference_points.sigmoid()


        query = query.permute(1, 0, 2)


        query_pos = query_pos.permute(1, 0, 2)

        inter_states, inter_references, inter_box_sizes, inter_edge_index, inter_edge_attr = self.decoder(

            query=query,

            key=None,

            value=mlvl_feats,

            query_pos=query_pos,

            reference_points=reference_points,

            reg_branches=reg_branches,

            cls_branches=cls_branches,

            direction_branches=direction_branches,

            velo_branches=velo_branches,

            ref_size=ref_size,

            pc_range=pc_range,

            track_mask=track_mask,

            **kwargs)


        return inter_states, inter_references, inter_box_sizes, inter_edge_index, inter_edge_attr


@TRANSFORMER_LAYER_SEQUENCE.register_module()

class DETR3DAssoTrackingTransformerDecoder(TransformerLayerSequence):


    def __init__(self, *args, return_intermediate=True,

                 association_network=dict(

                    type='EdgeAugmentedTransformerAssociationLayer'

                 ),

                 **kwargs):


        super(DETR3DAssoTrackingTransformerDecoder, self).__init__(*args, **kwargs)

        self.return_intermediate = return_intermediate

        self.asso_layers = ModuleList()

        for i in range(self.num_layers):

            self.asso_layers.append(ASSO_NET.build(association_network))


    def _build_det_track_graph(self, track_boxes, track_logits, det_boxes, det_logits, dist_thresh=10.0):


        det_center = copy.deepcopy(det_boxes[:, :2])

        track_center = copy.deepcopy(track_boxes[:, :2])


        num_det = det_center.size(0)

        num_track = track_center.size(0)


        adj = torch.ones(num_track, num_det,

                         dtype=torch.int32, device=det_center.device)

        edge_index = torch.nonzero(adj).transpose(1, 0).long()


        det_boxes_denorm = denormalize_bbox(det_boxes, None)

        track_boxes_denorm = denormalize_bbox(track_boxes, None)


        edge_attr = track_boxes_denorm[edge_index[0, :], :7] - det_boxes_denorm[edge_index[1, :], :7]


        return edge_index, edge_attr


    def forward(self,

                query,

                *args,

                reference_points=None,

                reg_branches=None,

                cls_branches=None,

                direction_branches=None,

                velo_branches=None,

                ref_size=None,

                pc_range=None,

                track_mask=None,

                **kwargs):


        output = query

        output_edge = None

        intermediate = []

        intermediate_reference_points = []

        intermediate_box_sizes = []

        intermediate_edge_index = []

        intermediate_edge_attr = []

        for lid, (layer, asso_layer) in enumerate(zip(self.layers, self.asso_layers)):

            reference_points_input = reference_points

            output = layer(

                output,

                *args,

                reference_points=reference_points_input,

                ref_size=ref_size,

                track_mask=track_mask,

                **kwargs)

            output = output.permute(1, 0, 2)


            if reg_branches is not None:

                tmp = reg_branches[lid](output)


                ref_pts_update = torch.cat(

                    [

                        tmp[..., :2],

                        tmp[..., 4:5],

                    ], dim=-1

                )

                ref_size_update = torch.cat(

                    [

                        tmp[..., 2:4],

                        tmp[..., 5:6]

                    ], dim=-1

                )

                assert reference_points.shape[-1] == 3


                new_reference_points = ref_pts_update + \
                    inverse_sigmoid(reference_points)

                new_reference_points = new_reference_points.sigmoid()

                reference_points = new_reference_points.detach()


                ref_size = ref_size + ref_size_update

                if lid > 0:

                    ref_size = ref_size.detach()


            if track_mask is not None:

                tmp_direction = direction_branches[lid](output)

                tmp_velo = velo_branches[lid](output)


                reference_points_global = copy.deepcopy(reference_points)

                reference_points_global[..., 0] = (reference_points_global[..., 0] *

                                                   (pc_range[3] - pc_range[0]) + pc_range[0])

                reference_points_global[..., 1] = (reference_points_global[..., 1] *

                                                   (pc_range[4] - pc_range[1]) + pc_range[1])

                reference_points_global[..., 2] = (reference_points_global[..., 2] *

                                                   (pc_range[5] - pc_range[2]) + pc_range[2])


                tmp_box = torch.cat([reference_points_global[..., 0:2], ref_size[..., 0:2],

                                    reference_points_global[..., 2:3], ref_size[..., 2:3],

                                    tmp_direction, tmp_velo], dim=2)


                tmp_track_box = tmp_box[:, track_mask, :].squeeze(0)

                tmp_det_box = tmp_box[:, ~track_mask, :].squeeze(0)


                tmp_cls = cls_branches[lid](output).detach()


                tmp_track_cls = tmp_cls[:, track_mask, :].squeeze(0)

                tmp_det_cls = tmp_cls[:, ~track_mask, :].squeeze(0)


                edge_index_cross, edge_attr_cross_pos = self._build_det_track_graph(

                    tmp_track_box.detach(), tmp_track_cls.detach(),

                    tmp_det_box.detach(), tmp_det_cls.detach())


                track_query = output[:, track_mask, :]

                det_query = output[:, ~track_mask, :]


                num_det = det_query.size(1)

                adj_det = torch.ones(num_det, num_det,

                                       dtype=torch.int32, device=track_query.device)

                edge_index_det = torch.nonzero(adj_det).transpose(1, 0).long()


                det_query, output_edge = asso_layer(track_query.squeeze(0),

                                                        det_query.squeeze(0),

                                                        edge_index_det,

                                                        edge_index_cross,

                                                        output_edge,

                                                        edge_attr_cross_pos)


                output = torch.cat([track_query, det_query.unsqueeze(0)], dim=1)


            output = output.permute(1, 0, 2)

            if self.return_intermediate:

                intermediate.append(output)

                intermediate_reference_points.append(reference_points)

                intermediate_box_sizes.append(ref_size)

                if track_mask is not None:

                    intermediate_edge_index.append(edge_index_cross)

                    intermediate_edge_attr.append(output_edge)


        if self.return_intermediate:

            return (torch.stack(intermediate),

                    torch.stack(intermediate_reference_points),

                    torch.stack(intermediate_box_sizes),

                    intermediate_edge_index,

                    intermediate_edge_attr)


        return output, reference_points, ref_size


@TRANSFORMER.register_module()

class MaskedDETR3DAssoTrackingTransformer(BaseModule):


    def __init__(self,

                 num_feature_levels=4,

                 num_cams=6,

                 decoder=None,

                 reference_points_aug=False,

                 **kwargs):

        super(MaskedDETR3DAssoTrackingTransformer, self).__init__(**kwargs)

        self.decoder = build_transformer_layer_sequence(decoder)

        self.embed_dims = self.decoder.embed_dims

        self.num_feature_levels = num_feature_levels

        self.num_cams = num_cams

        self.reference_points_aug = reference_points_aug

        self.init_layers()


    def init_layers(self):


        pass


    def init_weights(self):


        for p in self.parameters():

            if p.dim() > 1:

                nn.init.xavier_uniform_(p)


    def forward(self,

                mlvl_feats,

                query_embed,

                reference_points,

                ref_size,

                scene_query_embed,

                reg_branches=None,

                cls_branches=None,

                direction_branches=None,

                velo_branches=None,

                pc_range=None,

                with_turn_rate=False,

                track_mask=None,

                **kwargs):


        assert query_embed is not None

        bs = mlvl_feats[0].size(0)

        query_pos, query = torch.split(query_embed, self.embed_dims, dim=1)

        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)

        query = query.unsqueeze(0).expand(bs, -1, -1)

        reference_points = reference_points.unsqueeze(dim=0).expand(bs, -1, -1)

        ref_size = ref_size.unsqueeze(dim=0).expand(bs, -1, -1)


        scene_query_pos, scene_query = torch.split(scene_query_embed, self.embed_dims, dim=1)

        scene_query_pos = scene_query_pos.unsqueeze(0).expand(bs, -1, -1)

        scene_query = scene_query.unsqueeze(0).expand(bs, -1, -1)


        if self.training and self.reference_points_aug:

            reference_points = reference_points + \
                torch.randn_like(reference_points)

        reference_points = reference_points.sigmoid()


        query = query.permute(1, 0, 2)


        query_pos = query_pos.permute(1, 0, 2)

        scene_query = scene_query.permute(1, 0, 2)

        scene_query_pos = scene_query_pos.permute(1, 0, 2)


        inter_states, inter_references, inter_box_sizes, inter_scene_query, \
            inter_edge_index, inter_edge_attr = self.decoder(

            query=query,

            key=None,

            value=mlvl_feats,

            query_pos=query_pos,

            reference_points=reference_points,

            scene_query=scene_query,

            scene_query_pos=scene_query_pos,

            reg_branches=reg_branches,

            cls_branches=cls_branches,

            direction_branches=direction_branches,

            velo_branches=velo_branches,

            ref_size=ref_size,

            pc_range=pc_range,

            with_turn_rate=with_turn_rate,

            track_mask=track_mask,

            **kwargs)


        return inter_states, inter_references, inter_box_sizes, inter_scene_query, inter_edge_index, inter_edge_attr


@TRANSFORMER_LAYER_SEQUENCE.register_module()

class MaskedDETR3DAssoTrackingTransformerDecoder(TransformerLayerSequence):


    def __init__(self, *args, return_intermediate=True,

                 association_network=dict(

                    type='EdgeAugmentedTransformerAssociationLayer'

                 ),

                 **kwargs):


        super(MaskedDETR3DAssoTrackingTransformerDecoder, self).__init__(*args, **kwargs)

        self.return_intermediate = return_intermediate

        self.asso_layers = ModuleList()

        for i in range(self.num_layers):

            self.asso_layers.append(ASSO_NET.build(association_network))


    def _build_det_track_graph(self, track_boxes, track_logits, det_boxes, det_logits, dist_thresh=10.0):


        det_center = copy.deepcopy(det_boxes[:, :2])

        track_center = copy.deepcopy(track_boxes[:, :2])


        num_det = det_center.size(0)

        num_track = track_center.size(0)


        adj = torch.ones(num_track, num_det,

                         dtype=torch.int32, device=det_center.device)

        edge_index = torch.nonzero(adj).transpose(1, 0).long()


        det_boxes_denorm = denormalize_bbox(det_boxes, None)

        track_boxes_denorm = denormalize_bbox(track_boxes, None)


        edge_attr = track_boxes_denorm[edge_index[0, :], :7] - det_boxes_denorm[edge_index[1, :], :7]


        return edge_index, edge_attr


    def forward(self,

                query,

                *args,

                key=None,

                value=None,

                query_pos=None,

                reference_points=None,

                scene_query=None,

                scene_query_pos=None,

                reg_branches=None,

                cls_branches=None,

                direction_branches=None,

                velo_branches=None,

                ref_size=None,

                pc_range=None,

                with_turn_rate=False,

                track_mask=None,

                **kwargs):


        num_query = query.size(0)

        output = query

        output_edge = None

        query_pos = torch.cat([scene_query_pos, query_pos], dim=0)


        intermediate = []

        intermediate_scene_query = []

        intermediate_reference_points = []

        intermediate_box_sizes = []

        intermediate_edge_index = []

        intermediate_edge_attr = []

        for lid, (layer, asso_layer) in enumerate(zip(self.layers, self.asso_layers)):

            reference_points_input = reference_points


            output = torch.cat([scene_query, output], dim=0)


            output = layer(

                output,

                *args,

                key=key,

                value=value,

                query_pos=query_pos,

                reference_points=reference_points_input,

                ref_size=ref_size,

                track_mask=track_mask,

                num_query=num_query,

                **kwargs)

            output = output.permute(1, 0, 2)


            scene_query, output = torch.split(output, [1, num_query], dim=1)


            if reg_branches is not None:

                tmp = reg_branches[lid](output)


                ref_pts_update = torch.cat(

                    [

                        tmp[..., :2],

                        tmp[..., 4:5],

                    ], dim=-1

                )

                ref_size_update = torch.cat(

                    [

                        tmp[..., 2:4],

                        tmp[..., 5:6]

                    ], dim=-1

                )

                assert reference_points.shape[-1] == 3


                new_reference_points = ref_pts_update + \
                    inverse_sigmoid(reference_points)

                new_reference_points = new_reference_points.sigmoid()

                reference_points = new_reference_points.detach()


                ref_size = ref_size + ref_size_update

                if lid > 0:

                    ref_size = ref_size.detach()


            if track_mask is not None:

                tmp_direction = direction_branches[lid](output)

                tmp_velo = velo_branches[lid](output)

                tmp_cls = cls_branches[lid](output).detach()


                reference_points_global = copy.deepcopy(reference_points)

                reference_points_global[..., 0] = (reference_points_global[..., 0] *

                                                   (pc_range[3] - pc_range[0]) + pc_range[0])

                reference_points_global[..., 1] = (reference_points_global[..., 1] *

                                                   (pc_range[4] - pc_range[1]) + pc_range[1])

                reference_points_global[..., 2] = (reference_points_global[..., 2] *

                                                   (pc_range[5] - pc_range[2]) + pc_range[2])


                tmp_box = torch.cat([reference_points_global[..., 0:2], ref_size[..., 0:2],

                                    reference_points_global[..., 2:3], ref_size[..., 2:3],

                                    tmp_direction, tmp_velo], dim=2)


                tmp_scene_token_box = torch.zeros([1, 10], dtype=torch.float, device=scene_query.device)

                tmp_scene_token_cls = torch.zeros([1, 7], dtype=torch.float, device=scene_query.device)


                tmp_track_box = tmp_box[:, track_mask, :].squeeze(0)

                tmp_det_box = tmp_box[:, ~track_mask, :].squeeze(0)


                tmp_cls = cls_branches[lid](output).detach()


                tmp_track_cls = tmp_cls[:, track_mask, :].squeeze(0)

                tmp_det_cls = tmp_cls[:, ~track_mask, :].squeeze(0)


                track_query = output[:, track_mask, :]

                det_query = output[:, ~track_mask, :]


                tmp_track_box = torch.cat([tmp_scene_token_box, tmp_track_box], dim=0)

                tmp_track_cls = torch.cat([tmp_scene_token_cls, tmp_track_cls], dim=0)

                track_query = torch.cat([scene_query, track_query], dim=1)


                edge_index_cross, edge_attr_cross_pos = self._build_det_track_graph(

                    tmp_track_box.detach(), tmp_track_cls.detach(),

                    tmp_det_box.detach(), tmp_det_cls.detach())


                num_track = track_query.size(1)

                num_det = det_query.size(1)

                adj_det = torch.ones(num_det, num_det,

                                       dtype=torch.int32, device=track_query.device)

                edge_index_det = torch.nonzero(adj_det).transpose(1, 0).long()


                det_query, output_edge = asso_layer(track_query.squeeze(0),

                                                    det_query.squeeze(0),

                                                    edge_index_det,

                                                    edge_index_cross,

                                                    output_edge,

                                                    edge_attr_cross_pos)


                scene_query, track_query = torch.split(track_query, [1, num_track-1], dim=1)


                output = torch.cat([track_query, det_query.unsqueeze(0)], dim=1)


            output = output.permute(1, 0, 2)

            scene_query = scene_query.permute(1, 0, 2)


            if self.return_intermediate:

                intermediate.append(output)

                intermediate_reference_points.append(reference_points)

                intermediate_box_sizes.append(ref_size)

                intermediate_scene_query.append(scene_query)

                if track_mask is not None:

                    intermediate_edge_index.append(edge_index_cross)

                    intermediate_edge_attr.append(output_edge)


        if self.return_intermediate:

            return (torch.stack(intermediate),

                    torch.stack(intermediate_reference_points),

                    torch.stack(intermediate_box_sizes),

                    torch.stack(intermediate_scene_query),

                    intermediate_edge_index,

                    intermediate_edge_attr)


        return output, reference_points, ref_size


@TRANSFORMER_LAYER.register_module()

class MaskedDetrTransformerDecoderLayer(DetrTransformerDecoderLayer):


    def forward(self,

                query,

                key=None,

                value=None,

                query_pos=None,

                key_pos=None,

                attn_masks=None,

                query_key_padding_mask=None,

                key_padding_mask=None,

                num_query=None,

                **kwargs):


        norm_index = 0

        attn_index = 0

        ffn_index = 0

        identity = query

        if attn_masks is None:

            attn_masks = [None for _ in range(self.num_attn)]

        elif isinstance(attn_masks, torch.Tensor):

            attn_masks = [

                copy.deepcopy(attn_masks) for _ in range(self.num_attn)

            ]

            warnings.warn(f'Use same attn_mask in all attentions in '

                          f'{self.__class__.__name__} ')

        else:

            assert len(attn_masks) == self.num_attn, f'The length of ' \
                        f'attn_masks {len(attn_masks)} must be equal ' \
                        f'to the number of attention in ' \
                        f'operation_order {self.num_attn}'


        for layer in self.operation_order:

            if layer == 'self_attn':

                temp_key = temp_value = query

                query = self.attentions[attn_index](

                    query,

                    temp_key,

                    temp_value,

                    identity if self.pre_norm else None,

                    query_pos=query_pos,

                    key_pos=query_pos,

                    attn_mask=attn_masks[attn_index],

                    key_padding_mask=query_key_padding_mask,

                    **kwargs)

                attn_index += 1

                identity = query


            elif layer == 'norm':

                query = self.norms[norm_index](query)

                norm_index += 1


            elif layer == 'cross_attn':

                scene_query, query = torch.split(query, [1, num_query], dim=0)

                scene_query_pos, query_pos = torch.split(query_pos, [1, num_query], dim=0)

                query = self.attentions[attn_index](

                    query,

                    key,

                    value,

                    identity if self.pre_norm else None,

                    query_pos=query_pos,

                    key_pos=key_pos,

                    attn_mask=attn_masks[attn_index],

                    key_padding_mask=key_padding_mask,

                    **kwargs)

                query = torch.cat([scene_query, query], dim=0)

                query_pos = torch.cat([scene_query_pos, query_pos], dim=0)

                attn_index += 1

                identity = query


            elif layer == 'ffn':

                query = self.ffns[ffn_index](

                    query, identity if self.pre_norm else None)

                ffn_index += 1


        return query
