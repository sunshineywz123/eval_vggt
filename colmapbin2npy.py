import pycolmap
import numpy as np
from tqdm import tqdm
#read colmap binary file
colmap_path = "/home/SENSETIME/yuanweizhong/Downloads/colmap/triangulated/sparse/model"

#read colmap binary file
reconstruction = pycolmap.Reconstruction(colmap_path)

#get all images
images = reconstruction.images

#get all points
points = reconstruction.points3D

camera_poses = []
for image_id, image in tqdm(images.items(),desc="Processing images"):
    # print(image_id, image)
    # image.cam_from_world().rotation
    # R: Rotation3d(xyzw=[0.583991, -0.405165, 0.371747, 0.597159])
    # image.cam_from_world().translation
    # T: [ 47.59494079  -2.24487895 123.79467934]
    #转换为3*4
    R=image.cam_from_world().rotation.matrix()
    t=image.cam_from_world().translation
    import ipdb;ipdb.set_trace()
    word2camera = np.concatenate([R, t.reshape(-1, 1)], axis=1)
    camera2world = np.concatenate([R.T, -R.T@t.reshape(-1, 1)], axis=1)
    camera_poses.append(camera2world)

xyz = np.array([p.xyz for p in points.values()], dtype=np.float64)
#save xyz to npy
num_points = 20
np.save("xyz.npy", xyz)
#save camera_poses to npy
np.save("camera_poses.npy", np.array(camera_poses[:num_points]))