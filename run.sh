#!/bin/bash
conda activate torch_env_cuda
# python colmapbin2npy.py
# python ply2npy.py
#sample vggt ba
vggt_point=./vggt_ba_sparse_sample/points.ply
vggt_pose=./vggt_ba_sparse_sample/colmap_poses_20.npy
#df_sfm
# conda activate torch_env_cuda
# vggt_point=./df_sfmout_sample/colmap_points.ply
# vggt_pose=./df_sfmout_sample/colmap_poses_20.npy
#pi3 K
# vggt_point=./sample/result_K.ply
# vggt_pose=./sample/camera_poses_frame.npy
#with K
# vggt_point=./sample/result_K.npy
# vggt_pose=./sample/camera_poses_frame.npy
# vggt_point=./sample/result.npy
# vggt_pose=./sample/camera_poses_frame.npy
#0
# vggt_point=./result.npy
# vggt_pose=./camera_poses_frame.npy
#1
# vggt_point=./xyz.npy
# vggt_pose=./camera_poses.npy
#2
# vggt_point=./images_1725782004699999905_30.npy
# vggt_pose=./images_1725782004699999905_pose_30.npy

vggt_img=./images_1725782004699999905
gt_pose=./backend-pose-vehicle.txt
gt_lidar=./top_center_lidar
# python3 -m ipdb eval_vggt.py --gt_pose $gt_pose  --gt_lidar $gt_lidar --vggt_point $vggt_point --vggt_pose $vggt_pose --vggt_img $vggt_img

python3 eval_vggt.py --gt_pose $gt_pose  --gt_lidar $gt_lidar --vggt_point $vggt_point --vggt_pose $vggt_pose --vggt_img $vggt_img