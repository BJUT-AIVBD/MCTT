

from __future__ import division


import argparse

import copy

import logging

import mmcv

import os

import time

import torch

import warnings

from mmcv import Config, DictAction

from mmcv.runner import get_dist_info, init_dist

from os import path as osp


from mmdet3d import __version__

from mmdet3d.datasets import build_dataset

from mmdet3d.models import build_detector

from mmdet3d.utils import collect_env, get_root_logger

from mmdet.apis import set_random_seed, train_detector


from plugin.track.api.train import train_tracker


from prettytable import PrettyTable


def count_parameters(model, logger):

    table = PrettyTable(["Modules", "Parameters"])

    total_params = 0

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            continue

        param = parameter.numel()

        table.add_row([name, param])

        total_params += param

    logger.info(table)

    logger.info(f"Total Trainable Params: {total_params}")

    return total_params


def parse_args():

    parser = argparse.ArgumentParser(description='Train a detector')

    parser.add_argument('config', help='train config file path')

    parser.add_argument(

        '--work_file',

        '--work-file',

        dest='work_file',

        help='the directory used to save logs and models')

    parser.add_argument(

        '--work-dir',

        dest='work_file',

        help=argparse.SUPPRESS)

    parser.add_argument(

        '--resume-from', help='the checkpoint file to resume from')

    parser.add_argument(

        '--no-validate',

        action='store_true',

        help='whether not to evaluate the checkpoint during training')

    group_gpus = parser.add_mutually_exclusive_group()

    group_gpus.add_argument(

        '--gpus',

        type=int,

        help='number of gpus to use '

        '(only applicable to non-distributed training)')

    group_gpus.add_argument(

        '--gpu-ids',

        type=int,

        nargs='+',

        help='ids of gpus to use '

        '(only applicable to non-distributed training)')

    parser.add_argument('--seed', type=int, default=0, help='random seed')

    parser.add_argument(

        '--deterministic',

        action='store_true',

        help='whether to set deterministic options for CUDNN backend.')

    parser.add_argument(

        '--options',

        nargs='+',

        action=DictAction,

        help='override some settings in the used config, the key-value pair '

        'in xxx=yyy format will be merged into config file (deprecate), '

        'change to --cfg-options instead.')

    parser.add_argument(

        '--cfg-options',

        nargs='+',

        action=DictAction,

        help='override some settings in the used config, the key-value pair '

        'in xxx=yyy format will be merged into config file. If the value to '

        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '

        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '

        'Note that the quotation marks are necessary and that no white space '

        'is allowed.')

    parser.add_argument(

        '--launcher',

        choices=['none', 'pytorch', 'slurm', 'mpi'],

        default='none',

        help='job launcher')

    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument(

        '--autoscale-lr',

        action='store_true',

        help='automatically scale lr with the number of gpus')

    args = parser.parse_args()

    if 'LOCAL_RANK' not in os.environ:

        os.environ['LOCAL_RANK'] = str(args.local_rank)


    if args.options and args.cfg_options:

        raise ValueError(

            '--options and --cfg-options cannot be both specified, '

            '--options is deprecated in favor of --cfg-options')

    if args.options:

        warnings.warn('--options is deprecated in favor of --cfg-options')

        args.cfg_options = args.options


    return args


def main():


    args = parse_args()


    cfg = Config.fromfile(args.config)

    if args.cfg_options is not None:

        cfg.merge_from_dict(args.cfg_options)


    if cfg.get('custom_imports', None):

        from mmcv.utils import import_modules_from_strings

        import_modules_from_strings(**cfg['custom_imports'])


    if hasattr(cfg, 'plugin') & cfg.plugin:

        import importlib

        if hasattr(cfg, 'plugin_dir'):

            plugin_dir = cfg.plugin_dir

            _module_dir = os.path.dirname(plugin_dir)

            _module_dir = _module_dir.split('/')

            _module_path = _module_dir[0]


            for m in _module_dir[1:]:

                _module_path = _module_path + '.' + m

            print(_module_path)

            plg_lib = importlib.import_module(_module_path)

        else:


            _module_dir = os.path.dirname(args.config)

            _module_dir = _module_dir.split('/')

            _module_path = _module_dir[0]

            for m in _module_dir[1:]:

                _module_path = _module_path + '.' + m

            print(_module_path)

            plg_lib = importlib.import_module(_module_path)


    if cfg.get('cudnn_benchmark', False):

        torch.backends.cudnn.benchmark = True


    if args.work_file is not None:


        cfg.work_dir = args.work_file

    elif cfg.get('work_dir', None) is None:


        cfg.work_dir = osp.join('./work_files',

                                osp.splitext(osp.basename(args.config))[0])

    if args.resume_from is not None:

        cfg.resume_from = args.resume_from

    if args.gpu_ids is not None:

        cfg.gpu_ids = args.gpu_ids

    else:

        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)


    if args.autoscale_lr:


        cfg.optimizer['lr'] = cfg.optimizer['lr'] * len(cfg.gpu_ids) / 8


    if args.launcher == 'none':

        distributed = False

    else:

        distributed = True

        init_dist(args.launcher, **cfg.dist_params)


        _, world_size = get_dist_info()

        cfg.gpu_ids = range(world_size)


    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))


    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))


    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())

    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')

    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)


    logging_filter = logging.Filter('mmdet')

    logging_filter.filter = lambda record: record.find('mmdet') != -1


    meta = dict()


    env_info_dict = collect_env()

    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])

    dash_line = '-' * 60 + '\n'

    logger.info('Environment info:\n' + dash_line + env_info + '\n' +

                dash_line)

    meta['env_info'] = env_info

    meta['config'] = cfg.pretty_text


    logger.info(f'Distributed training: {distributed}')

    logger.info(f'Config:\n{cfg.pretty_text}')


    if args.seed is not None:

        logger.info(f'Set random seed to {args.seed}, '

                    f'deterministic: {args.deterministic}')

        set_random_seed(args.seed, deterministic=args.deterministic)

    cfg.seed = args.seed

    meta['seed'] = args.seed

    meta['exp_name'] = osp.basename(args.config)


    model = build_detector(

        cfg.model,

        train_cfg=cfg.get('train_cfg'),

        test_cfg=cfg.get('test_cfg'))


    logger.info(f'Model:\n{model}')

    datasets = [build_dataset(cfg.data.train)]

    if len(cfg.workflow) == 2:

        val_dataset = copy.deepcopy(cfg.data.val)


        if 'dataset' in cfg.data.train:

            val_dataset.pipeline = cfg.data.train.dataset.pipeline

        else:

            val_dataset.pipeline = cfg.data.train.pipeline


        val_dataset.test_mode = False

        datasets.append(build_dataset(val_dataset))

    if cfg.checkpoint_config is not None:


        cfg.checkpoint_config.meta = dict(

            mmdet_version=__version__,

            config=cfg.pretty_text,

            CLASSES=datasets[0].CLASSES)


    model.CLASSES = datasets[0].CLASSES


    print("Count trainable params")

    count_parameters(model, logger)


    train_tracker(

        model,

        datasets,

        cfg,

        distributed=distributed,

        validate=(not args.no_validate),

        timestamp=timestamp,

        meta=meta)


if __name__ == '__main__':

    main()

