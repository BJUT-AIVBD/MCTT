# Environment:

- Python 3.8
- CUDA 11.3
- PyTorch 1.10.0
- `mmdet==2.25.3`
- `mmsegmentation==0.30.0`
- `numpy==1.21.0`
- `nuscenes-devkit`
- `motmetrics==1.1.3`

# Commands:

bash mctt.sh install

bash mctt.sh prepare-data

bash mctt.sh prepare-data /path/to/nuscenes

bash mctt.sh train detr3d --work_file ./work_files/mctt_detr3d

bash mctt.sh train-dist detr3d 2 --work_file ./work_files/mctt_detr3d

bash mctt.sh test detr3d /path/to/checkpoint.pth ./work_files/results --eval map

# Note:
Need to install an earlier version of mmdetection3d (0.1x) in the root directory
