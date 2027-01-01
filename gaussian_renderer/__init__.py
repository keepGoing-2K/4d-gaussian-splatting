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

import torch
from torch.nn import functional as F
import math
from .diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer    # CUDA 光栅化器及其配置类
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh, eval_shfs_4d    # 球谐求值（三维 SH / 四维 SH）

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    """
        创建屏幕空间梯度载体，用于记录高斯二维投影位置的梯度
    """
    # 创建全零张量，用于承接屏幕空间二维均值，并使 PyTorch 返回该均值的梯度
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()    # 非叶子节点保留梯度
    except:
        pass

    # Set up rasterization configuration
    """
        根据相机视场角和内外参配置光栅化所需的相机参数
    """
    # 根据相机水平和垂直视场角，计算半视场角的正切值
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 配置高斯光栅化参数
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),                            # 目标渲染图像的高度和宽度
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,                                                            # 水平和垂直半视场角的正切值
        tanfovy=tanfovy,
        bg=bg_color if not pipe.env_map_res else torch.zeros(3, device="cuda"),     # 启用环境贴图时使用黑色作为基础背景 
        scale_modifier=scaling_modifier,                                            # 高斯尺度调整系数 
        viewmatrix=viewpoint_camera.world_view_transform,                           # 世界坐标到相机坐标的变换矩阵
        projmatrix=viewpoint_camera.full_proj_transform,                            # 完整投影变换矩阵
        sh_degree=pc.active_sh_degree,                                              # 当前激活的空间球谐函数阶数
        sh_degree_t=pc.active_sh_degree_t,                                          # 当前激活的时间基函数阶数
        campos=viewpoint_camera.camera_center,                                      # 相机在世界坐标系中的位置
        timestamp=viewpoint_camera.timestamp,                                       # 当前相机对应的时间戳
        time_duration=pc.time_duration[1]-pc.time_duration[0],                      # 动态场景的总时间跨度
        rot_4d=pc.rot_4d,                                                           # 是否启用完整的 4D 旋转
        gaussian_dim=pc.gaussian_dim,                                               # 高斯维度，3 或 4
        force_sh_3d=pc.force_sh_3d,                                                 # 是否强制使用传统 3D 球谐函数表示颜色
        prefiltered=False,                                                          # 是否已进行预过滤
        debug=pipe.debug                                                            # 是否开启 CUDA 光栅化调试模式
    )

    # 根据上述配置创建高斯光栅化器
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz            # 获取高斯的三维空间中心，形状为 (N, 3)
    means2D = screenspace_points    # 设置屏幕空间梯度载体，用于接收投影位置的梯度
    opacity = pc.get_opacity        # 获取经过 Sigmoid 激活后的高斯不透明度，形状为 (N, 1)

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    scales_t = None
    rotations = None
    rotations_r = None
    ts = None
    cov3D_precomp = None
    prefilter_var = -1.0    # 默认不启用额外的时间预过滤方差

    """
        根据配置选择在 Python 中预计算协方差，或将高斯属性交给 CUDA 计算
    """
    if pipe.compute_cov3D_python:    # 判断是否在 Python 中提前计算高斯协方差
        if pc.rot_4d:    # 如果启用完整的 4D 旋转，计算当前时间下的条件三维协方差和均值偏移
            cov3D_precomp, delta_mean = pc.get_current_covariance_and_mean_offset(scaling_modifier, viewpoint_camera.timestamp)
            means3D = means3D + delta_mean    # 将条件均值偏移量加到原始三维中心，得到当前时刻的条件均值
        else:
            cov3D_precomp = pc.get_covariance(scaling_modifier)     # 不使用完整 4D 旋转时，直接根据三维尺度和旋转计算空间协方差
        
        if pc.gaussian_dim == 4:    # 如果是 4D 高斯，则根据当前时间戳计算时间边缘权重
            marginal_t = pc.get_marginal_t(viewpoint_camera.timestamp)
            opacity = opacity * marginal_t    # 使用时间边缘权重调整高斯的不透明度
    else:    # 将尺度和旋转参数传给 CUDA，由光栅化器计算协方差
        scales = pc.get_scaling    # 把尺度和旋转参数传给 CUDA 光栅化器
        rotations = pc.get_rotation
        if pc.gaussian_dim == 4:    # 4D 高斯额外传入时间尺度和时间中心
            scales_t = pc.get_scaling_t
            ts = pc.get_t

            if pc.rot_4d:    # 如果启用完整 4D 旋转，额外传入第二个四元数
                rotations_r = pc.get_rotation_r
            
            if pc.prefilter_var > 0.0:    # 如果设置了时间预过滤方差，则传入光栅化器
                prefilter_var = pc.prefilter_var

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.

    # 初始化颜色相关变量
    shs = None
    colors_precomp = None

    """
        根据配置选择直接使用指定颜色、Python 计算 SH 颜色或交由 CUDA 计算颜色
    """
    if override_color is None:    # 如果没有指定外部颜色，则根据高斯自身的 SH 系数计算颜色
        if pipe.convert_SHs_python:    # 判断是否在 Python 中提前计算 SH 到 RGB 的转换
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, pc.get_max_sh_channels)    # (N, 3, max_sh_channels)
            if pipe.compute_cov3D_python:     
                dir_pp = (means3D - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)).detach()    # 计算高斯中心到相机中心的方向向量
            else:
                _, delta_mean = pc.get_current_covariance_and_mean_offset(scaling_modifier, viewpoint_camera.timestamp)    # 如果没有提前计算协方差，则额外计算当前时间下的均值偏移
                dir_pp = ((means3D + delta_mean) - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)).detach()    # 使用当前时间下的条件均值计算观察方向
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)    # 对观察方向进行单位化

            if pc.gaussian_dim == 3 or pc.force_sh_3d:      # 3D 高斯，或者强制使用 3D SH 的 4D 高斯
                sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)     # 根据当前观察方向计算 SH 颜色
            elif pc.gaussian_dim == 4:    # 使用 4D SH（4DSH）计算时空相关颜色
                dir_t = (pc.get_t - viewpoint_camera.timestamp).detach()    # 计算高斯时间中心与当前相机时间戳的差值
                sh2rgb = eval_shfs_4d(pc.active_sh_degree, pc.active_sh_degree_t, shs_view, dir_pp_normalized, dir_t, pc.time_duration[1] - pc.time_duration[0])    # 根据空间观察方向和时间差计算 4DSH 颜色
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)    # 将 SH 输出转换为 RGB，并限制颜色下界不小于 0
        else:    # 不在 Python 中计算颜色，将 SH 系数直接交给 CUDA 光栅化器
            shs = pc.get_features    
            if pc.gaussian_dim == 4 and ts is None:    # 如果是 4D 高斯且时间中心尚未赋值，则获取每个高斯的时间中心
                ts = pc.get_t
    else:    # 如果用户提供了指定颜色，则直接使用指定颜色，不再计算 SH
        colors_precomp = override_color
    
    flow_2d = torch.zeros_like(pc.get_xyz[:,:2])    # 初始化二维光流占位张量，形状为 (N, 2)
    
    # Prefilter
    if pipe.compute_cov3D_python and pc.gaussian_dim == 4:     # 时间预过滤：仅在 Python 预计算协方差且使用 4D 高斯时执行
        mask = marginal_t[:,0] > 0.05    # 根据当前时间的边缘权重筛选高斯，保留权重大于 0.05 的高斯
        if means2D is not None:    # 使用时间掩码同步筛选需要参与渲染的高斯属性
            means2D = means2D[mask]    
        if means3D is not None:
            means3D = means3D[mask]
        if ts is not None:
            ts = ts[mask]
        if shs is not None:
            shs = shs[mask]
        if colors_precomp is not None:
            colors_precomp = colors_precomp[mask]
        if opacity is not None:
            opacity = opacity[mask]
        if scales is not None:
            scales = scales[mask]
        if scales_t is not None:
            scales_t = scales_t[mask]
        if rotations is not None:
            rotations = rotations[mask]
        if rotations_r is not None:
            rotations_r = rotations_r[mask]
        if cov3D_precomp is not None:
            cov3D_precomp = cov3D_precomp[mask]
        if flow_2d is not None:
            flow_2d = flow_2d[mask]
    
    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # 调用 CUDA 高斯光栅化器，将当前视角下的高斯投影并渲染成图像
    rendered_image, radii, depth, alpha, flow, covs_com = rasterizer(
        means3D=means3D,                # 高斯当前时刻的三维空间中心
        means2D=means2D,                # 屏幕空间梯度载体
        shs=shs,                        # 高斯的 SH / 4DSH 系数
        colors_precomp=colors_precomp,  # 预先计算好的 RGB 颜色
        flow_2d=flow_2d,                # 每个高斯对应的二维光流输入
        opacities=opacity,              # 高斯不透明度
        ts=ts,                          # 高斯的时间中心
        scales=scales,                  # 高斯的三维空间尺度
        scales_t=scales_t,              # 高斯的时间尺度
        rotations=rotations,            # 第一个旋转四元数
        rotations_r=rotations_r,        # 第二个旋转四元数（4D 旋转）
        cov3D_precomp=cov3D_precomp,    # 预先计算好的三维协方差
        prefilter_var=prefilter_var     # 时间预过滤方差
    )
    
    if pipe.env_map_res:
        assert pc.env_map is not None    # 确保高斯模型中已经创建环境贴图
        R = 60    # 设置环境球的半径
        rays_o, rays_d = viewpoint_camera.get_rays()    # 获取每个像素对应的相机射线起点和单位方向
        delta = ((rays_o*rays_d).sum(-1))**2 - (rays_d**2).sum(-1)*((rays_o**2).sum(-1)-R**2)    # 计算射线与半径为 R 的球面相交时的判别式
        assert (delta > 0).all()    # 确保射线与球面存在实数交点
        t_inter = -(rays_o*rays_d).sum(-1)+torch.sqrt(delta)/(rays_d**2).sum(-1)    # 求射线与球面的较远交点对应的射线参数
        xyz_inter = rays_o + rays_d * t_inter.unsqueeze(-1)    # 根据射线方程计算交点的三维坐标
        tu = torch.atan2(xyz_inter[...,1:2], xyz_inter[...,0:1]) / (2 * torch.pi) + 0.5 # theta    # 将球面交点转换成水平方向的纹理坐标 u
        tv = torch.acos(xyz_inter[...,2:3] / R) / torch.pi     # 将球面交点转换成垂直方向的纹理坐标 v
        texcoord = torch.cat([tu, tv], dim=-1) * 2 - 1    # 拼接 u、v，并映射到 grid_sample 所需的 [-1, 1] 范围
        bg_color_from_envmap = F.grid_sample(pc.env_map[None], texcoord[None])[0] # 3,H,W    # 根据纹理坐标从可学习环境贴图中采样 RGB 背景颜色
        # mask2 = (0 < xyz_inter[...,0]) & (xyz_inter[...,1] > 0) # & (xyz_inter[...,2] > -19)
        rendered_image = rendered_image + (1 - alpha) * bg_color_from_envmap # * mask2[None]    # 使用剩余透射率 (1-alpha) 将背景与高斯图像合成
    
    if pipe.compute_cov3D_python and pc.gaussian_dim == 4:
        radii_all = radii.new_zeros(mask.shape)
        radii_all[mask] = radii    # 将保留高斯的半径按 mask 填回，被过滤的位置保持为 0
    else:
        radii_all = radii

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {
        "render": rendered_image,                   # 最终 RGB 渲染图像
        "viewspace_points": screenspace_points,     # 原始屏幕空间梯度载体
        "visibility_filter": radii_all > 0,         # 判断每个高斯是否参与有效投影
        "radii": radii_all,                         # 所有高斯对应的屏幕空间投影半径
        "depth": depth,                             # 深度图
        "alpha": alpha,                             # 像素级累积不透明度图
        "flow": flow                                # 二维光流图
    }
