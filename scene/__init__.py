#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.data_utils import CameraDataset

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0], num_pts=100_000, num_pts_ratio=1.0, time_duration=None):
        """b
        :param path: Path to colmap scene main folder.
        """

        """
            高斯点云与数量的生成过程，训练中稠密化会增加、剪枝会减少，最终数量动态变化
        """

        # 记录模型输出路径与高斯模型实例
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.white_background = args.white_background

        # 指定加载已有模型的迭代号；load_iteration 为 -1 时自动搜索最大迭代号
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        # 训练与测试相机容器
        self.train_cameras = {}     # 每个 Camera 对象都包含对应的图像、相机内外参、时间戳等信息
        self.test_cameras = {}

        if os.path.exists(os.path.join(args.source_path, "sparse")):    # 若数据目录存在 sparse 子目录，按 COLMAP 场景加载
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval, num_pts_ratio=num_pts_ratio)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):    # 若存在 transforms_train.json 文件，按 Blender 场景加载
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval, num_pts=num_pts, time_duration=time_duration, extension=args.extension, num_extra_pts=args.num_extra_pts, frame_ratio=args.frame_ratio, dataloader=args.dataloader)
        else:    
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            # 打开原始点云文件与目标文件，复制点云到输出目录
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []    # 初始化相机信息列表
            camlist = []    # 初始化相机列表
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)     # 测试相机
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)    # 训练相机
                
            # 遍历相机，转换为可序列化的 JSON 结构
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))   
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        """
            场景尺度就是给整个重建场景确定一个参考大小，使程序能够判断某个高斯相对于场景是大还是小，从而决定对需要增密的高斯执行 Clone 还是 Split
        """
        self.cameras_extent = scene_info.nerf_normalization["radius"]    # 记录场景归一化半径，作为空间尺度基准（用于学习率缩放与稠密化阈值判断）

        # 将训练与测试相机信息转换为 Camera 对象列表，按当前尺度缩放图像，存入字典
        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if args.loaded_pth:    # 若提供预训练 4D 高斯参数文件，直接加载该文件初始化高斯模型
            self.gaussians.create_from_pth(args.loaded_pth, self.cameras_extent)
        else:    # 否则按迭代恢复或由初始点云创建
            if self.loaded_iter:    # 若指定了要恢复的迭代号，从该迭代保存的点云文件加载高斯参数
                self.gaussians.load_ply(os.path.join(self.model_path,
                                                            "point_cloud",
                                                            "iteration_" + str(self.loaded_iter),
                                                            "point_cloud.ply"))
            else:    # 否则由场景初始点云创建高斯，用于从头训练
                self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

                """
                    create_from_pcd 不是往旧空张量里写数据，而是用点云数据创建全新张量，再赋值给同名属性，
                    从而替换掉 __init__ 时设置的 (0,) 空张量。结果是属性指向形状为 (N, ...) 的新张量，空
                    张量被丢弃。
                """

    def save(self, iteration):
        torch.save((self.gaussians.capture(), iteration), self.model_path + "/chkpnt" + str(iteration) + ".pth")

    def getTrainCameras(self, scale=1.0):
        return CameraDataset(self.train_cameras[scale].copy(), self.white_background)
        
    def getTestCameras(self, scale=1.0):
        return CameraDataset(self.test_cameras[scale].copy(), self.white_background)