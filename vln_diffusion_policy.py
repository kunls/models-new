import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler, DDIMScheduler

from .vint_encoder import UnifiedVINTEncoder
from .diffusion_policy_1d import ConditionalUnet1D
from src.utils.normalizer import LinearNormalizer

class VLNDiffusionPolicy(nn.Module):
    """
    端到端 VLN 扩散策略模型
    包含：感知编码器 (UnifiedVINTEncoder) + 决策去噪器 (ConditionalUnet1D)
    """
    def __init__(self, config, encoder, unet, dataset_stats):
        super().__init__()
        self.encoder = encoder
        self.unet = unet
        if dataset_stats is None:
            raise ValueError("必须提供 dataset_stats 以启用轨迹归一化")
        self.normalizer = LinearNormalizer(dataset_stats)
        
        # 噪声调度器
        # 训练：DDPM (保持与训练步数一致)
        self.train_scheduler = DDPMScheduler(
            num_train_timesteps=100,
            beta_schedule='squaredcos_cap_v2', # 针对图像/连续特征通常效果较好
            clip_sample=True,
            prediction_type='epsilon' # 预测噪声
        )
        # 推理：DDIM，可安全减步数
        self.inference_steps = config.get('inference_steps', 20)
        self.eval_scheduler = DDIMScheduler.from_config(self.train_scheduler.config)

    def forward(self, batch):
        """
        训练时的前向传播：计算 Loss
        """
        device = self.unet.parameters().__next__().device
        
        # 1. 准备 Ground Truth 轨迹 (B, T, C) 并归一化
        gt_trajectory = batch['trajectory'].to(device)
        normalized_trajectory = self.normalizer.normalize(gt_trajectory)
        batch_size = normalized_trajectory.shape[0]

        # 2. 提取多模态特征 (Conditioning)
        # Encoder 的输出直接作为梯度流动的桥梁
        # 支持双流架构：如果提供了current_image_nav和current_image_sem，使用它们；否则使用rgb作为向后兼容
        obs_rgb_nav = batch.get('current_image_nav', batch.get('rgb', None))
        obs_rgb_sem = batch.get('current_image_sem', batch.get('rgb', None))
        landmark_rgb = batch.get('landmark_crop', batch.get('landmark_rgb', None))
        
        if obs_rgb_nav is not None:
            obs_rgb_nav = obs_rgb_nav.to(device)
        if obs_rgb_sem is not None:
            obs_rgb_sem = obs_rgb_sem.to(device)
        if landmark_rgb is not None:
            landmark_rgb = landmark_rgb.to(device)
        
        obs_depth = None
        if 'depth' in batch:
            obs_depth = batch['depth'].to(device)
        elif 'depth_map' in batch:
            obs_depth = batch['depth_map'].to(device)

        history_rgb = batch.get('history_images', None)
        if history_rgb is not None:
            history_rgb = history_rgb.to(device)
        
        skill = None
        if 'skill' in batch:
            skill = batch['skill'].to(device).long()
        elif 'intent' in batch:
            skill = batch['intent'].to(device).long()
        
        angle = batch.get('angle', None)
        if angle is not None:
            angle = angle.to(device).long()
        
        global_cond = self.encoder(
            obs_rgb_nav=obs_rgb_nav,
            obs_rgb_sem=obs_rgb_sem,
            obs_depth=obs_depth,
            skill=skill,
            angle=angle,
            landmark_rgb=landmark_rgb,
            history_rgb=history_rgb
        )

        # 3. 扩散过程：采样噪声和时间步
        noise = torch.randn_like(normalized_trajectory)
        timesteps = torch.randint(
            0, self.train_scheduler.config.num_train_timesteps, 
            (batch_size,), device=device
        ).long()

        # 4. 加噪 (Forward Diffusion)
        noisy_trajectory = self.train_scheduler.add_noise(
            normalized_trajectory, noise, timesteps
        )

        # 5. 预测噪声 (Reverse Diffusion Step)
        pred_noise = self.unet(noisy_trajectory, timesteps, global_cond)

        # 6. 计算损失 (MSE Loss)
        loss = F.mse_loss(pred_noise, noise)
        
        return loss

    @torch.no_grad()
    def predict_action(self, batch):
        """
        推理/验证时的生成函数
        """
        device = self.unet.parameters().__next__().device
        
        # 1. 编码条件
        # 支持双流架构
        obs_rgb_nav = batch.get('current_image_nav', batch.get('rgb', None))
        obs_rgb_sem = batch.get('current_image_sem', batch.get('rgb', None))
        landmark_rgb = batch.get('landmark_crop', batch.get('landmark_rgb', None))
        
        if obs_rgb_nav is not None:
            obs_rgb_nav = obs_rgb_nav.to(device)
        if obs_rgb_sem is not None:
            obs_rgb_sem = obs_rgb_sem.to(device)
        if landmark_rgb is not None:
            landmark_rgb = landmark_rgb.to(device)

        obs_depth = None
        if 'depth' in batch:
            obs_depth = batch['depth'].to(device)
        elif 'depth_map' in batch:
            obs_depth = batch['depth_map'].to(device)

        history_rgb = batch.get('history_images', None)
        if history_rgb is not None:
            history_rgb = history_rgb.to(device)
        
        skill = None
        if 'skill' in batch:
            skill = batch['skill'].to(device).long()
        elif 'intent' in batch:
            skill = batch['intent'].to(device).long()
        
        angle = batch.get('angle', None)
        if angle is not None:
            angle = angle.to(device).long()

        global_cond = self.encoder(
            obs_rgb_nav=obs_rgb_nav,
            obs_rgb_sem=obs_rgb_sem,
            obs_depth=obs_depth,
            skill=skill,
            angle=angle,
            landmark_rgb=landmark_rgb,
            history_rgb=history_rgb
        )
        
        # 2. 初始化随机噪声轨迹
        # 获取batch size，优先使用obs_rgb_nav，否则使用其他可用的图像键
        if obs_rgb_nav is not None:
            B = obs_rgb_nav.shape[0]
        elif 'rgb' in batch:
            B = batch['rgb'].shape[0]
        elif 'current_image' in batch:
            B = batch['current_image'].shape[0]
        else:
            raise ValueError("无法确定batch size：batch中缺少图像数据")
        T = self.unet.traj_len
        C = self.unet.action_dim
        trajectory = torch.randn(B, T, C, device=device)
        
        # 3. 逐步去噪
        self.eval_scheduler.set_timesteps(self.inference_steps)
        for t in self.eval_scheduler.timesteps:
            # 构造 batch time
            timesteps = torch.full((B,), t, device=device, dtype=torch.long)
            
            # 预测噪声
            noise_pred = self.unet(trajectory, timesteps, global_cond)
            
            # 移除噪声 (Update Step)
            trajectory = self.eval_scheduler.step(noise_pred, t, trajectory).prev_sample
            
        # 4. 反归一化输出
        return self.normalizer.unnormalize(trajectory)