import numpy as np
import struct
import os

def export_first_n_poses_from_colmap(colmap_path, output_path, n_poses=20):
    """
    从COLMAP导出前N个位姿（按时间戳排序）
    """
    images_file = os.path.join(colmap_path, "images.bin")
    
    # 读取所有图像数据
    images = {}
    with open(images_file, "rb") as fid:
        num_reg_images = struct.unpack("<Q", fid.read(8))[0]
        print(f"COLMAP中包含 {num_reg_images} 个图像")
        
        for i in range(num_reg_images):
            try:
                # 读取图像ID
                image_id = struct.unpack("<I", fid.read(4))[0]
                
                # 读取四元数和平移向量
                qvec = struct.unpack("<4d", fid.read(32))
                tvec = struct.unpack("<3d", fid.read(24))
                # 跳过相机ID
                fid.read(4)
                
                # 读取图像名称
                image_name = b""
                while True:
                    char = fid.read(1)
                    if not char or char == b'\x00':
                        break
                    image_name += char
                image_name = image_name.decode('utf-8')
                
                # 跳过2D点数据
                num_points2D = struct.unpack("<Q", fid.read(8))[0]
                fid.read(24 * num_points2D)
                
                # 提取时间戳
                try:
                    timestamp = int(os.path.splitext(image_name)[0])
                    images[image_id] = {
                        'qvec': np.array(qvec),
                        'tvec': np.array(tvec),
                        'name': image_name,
                        'timestamp': timestamp
                    }
                except ValueError:
                    print(f"无法解析图像 {image_name} 的时间戳")
                    
            except Exception as e:
                print(f"读取图像 {i+1} 时出错: {e}")
                break
    
    # 按时间戳排序
    sorted_images = sorted(images.items(), key=lambda x: x[1]['timestamp'])
    
    # 选择前N个图像
    selected_images = sorted_images[:n_poses]
    print(f"选择前 {len(selected_images)} 个图像:")
    
    poses = []
    for i, (image_id, image_data) in enumerate(selected_images):
        timestamp = image_data['timestamp']
        name = image_data['name']
        print(f"  {i+1}: {name} (时间戳: {timestamp})")
        
        # 转换位姿
        qvec = image_data['qvec']
        tvec = image_data['tvec']
        
        # 四元数到旋转矩阵
        R = qvec2rotmat(qvec)
        
        # COLMAP使用world-to-camera，转换为camera-to-world
        R_cw = R.T
        t_cw = -R_cw @ tvec
        
        # 构造3x4位姿矩阵
        pose = np.hstack([R_cw, t_cw.reshape(3, 1)])
        poses.append(pose)
    
    # 保存位姿
    poses_array = np.array(poses)
    np.save(output_path, poses_array)
    
    print(f"\n成功导出 {len(poses)} 个位姿")
    print(f"位姿形状: {poses_array.shape}")
    print(f"保存到: {output_path}")
    
    return poses_array

def qvec2rotmat(qvec):
    """四元数转旋转矩阵"""
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])

if __name__ == "__main__":
    # colmap_path = "/home/SENSETIME/yuanweizhong/Downloads/DetectorFreeSfM_loftr_official_coarse_only__scratch_intrinsic_sample/colmap_refined"
    colmap_path = '/data/senseauto/高速远距离数据/2024_09_08_07_53_23_pathway_pilotGtParser/eval_vggt/sparse/'
    poses = export_first_n_poses_from_colmap(colmap_path, "colmap_poses_20.npy", 20)
    
    # 比较与原始文件
    print("\n比较原始pose文件:")
    try:
        original_poses = np.load("images_1725782004699999905_pose_30.npy")
        print(f"原始pose形状: {original_poses.shape}")
        print(f"新导出pose形状: {poses.shape}")
        
        print(f"\n原始pose前3个位姿的平移部分:")
        for i in range(min(3, original_poses.shape[0])):
            print(f"  位姿 {i}: {original_poses[i, :, 3]}")
            
        print(f"\n新导出pose前3个位姿的平移部分:")
        for i in range(min(3, poses.shape[0])):
            print(f"  位姿 {i}: {poses[i, :, 3]}")
            
    except Exception as e:
        print(f"读取原始pose文件失败: {e}")
