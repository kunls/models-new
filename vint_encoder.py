import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchvision.models as models
import logging
import math
from typing import Optional, Dict
from omegaconf import DictConfig
from efficientnet_pytorch import EfficientNet

logger = logging.getLogger(__name__)


class VINTVisualBackbone(nn.Module):
    """
    完全复刻 VINT 的观测编码器部分 (EfficientNet-B0 + Compression Layer)
    
    这个类封装了 VINT 的 obs_encoder 和 compress_obs_enc，用于无缝加载 VINT 预训练权重。
    """
    def __init__(self, model_name='efficientnet-b0', encoding_size=512):
        super().__init__()
        # 1. 初始化 EfficientNet-B0 (与 VINT 源码一致)
        self.backbone = EfficientNet.from_name(model_name, in_channels=3)
        
        # 获取 EfficientNet 的输出特征维度 (通常是 1280)
        self.feature_dim = self.backbone._fc.in_features
        
        # 2. 初始化压缩层 (Linear: 1280 -> encoding_size)
        if self.feature_dim != encoding_size:
            self.compress_layer = nn.Linear(self.feature_dim, encoding_size)
        else:
            self.compress_layer = nn.Identity()
            
    def forward(self, x, return_spatial=False):
        """
        Args:
            x: (B, 3, H, W) 输入图像，注意分辨率应为 85x64 (VINT 训练分辨率)
            return_spatial: 如果为 True，返回空间特征 (B, encoding_size, h, w)；
                            如果为 False，返回全局特征 (B, encoding_size)
        
        Returns:
            features: 根据 return_spatial 返回空间或全局特征
        """
        # 提取特征 (B, 1280, H/32, W/32)
        # EfficientNet 的 extract_features 返回的是空间特征
        features = self.backbone.extract_features(x)
        
        if return_spatial:
            # 将 Linear 层应用到每个空间位置
            # (B, C, H, W) -> (B, H, W, C)
            features = features.permute(0, 2, 3, 1) 
            # (B, H, W, 1280) -> (B, H, W, encoding_size)
            features = self.compress_layer(features)
            # (B, H, W, encoding_size) -> (B, encoding_size, H, W)
            features = features.permute(0, 3, 1, 2)
            return features
        else:
            # VINT 原文的全局池化逻辑
            # 使用 AdaptiveAvgPool2d 进行全局平均池化
            if hasattr(self.backbone, '_avg_pooling'):
                features = self.backbone._avg_pooling(features) # (B, 1280, 1, 1)
            else:
                # 如果没有 _avg_pooling，使用标准的全局平均池化
                features = F.adaptive_avg_pool2d(features, (1, 1)) # (B, 1280, 1, 1)
            features = features.flatten(start_dim=1)        # (B, 1280)
            # Dropout (如果存在)
            if hasattr(self.backbone, '_dropout') and self.backbone._dropout is not None:
                features = self.backbone._dropout(features)
            features = self.compress_layer(features)        # (B, encoding_size)
            return features


def load_vint_weights(model: VINTVisualBackbone, checkpoint_path: str):
    """
    从 VINT 官方 Checkpoint 加载权重
    
    支持多种 checkpoint 格式：
    - 直接保存的 state_dict
    - 包含 'model' 键的字典（可能是 state_dict 或模型对象）
    - 包含 'state_dict' 或 'model_state_dict' 的嵌套字典
    - 模型对象（nn.Module），需要调用 .state_dict() 提取
    
    Args:
        model: VINTVisualBackbone 实例
        checkpoint_path: VINT checkpoint 文件路径
    `
    Returns:
        model: 加载权重后的模型
    """
    if not torch.cuda.is_available():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    else:
        checkpoint = torch.load(checkpoint_path)
        
    # VINT 的 checkpoint 可能直接保存了 state_dict，也可能包含在 'model' 键中
    # 这里的逻辑需要增强以处理 "pickled model object"
    raw_obj = checkpoint.get('model', checkpoint)
    
    state_dict = None
    if isinstance(raw_obj, dict):
        # 情况 A: 'model' 对应的是一个 state_dict (通常是训练保存的)
        state_dict = raw_obj
    elif hasattr(raw_obj, 'state_dict'):
        # 情况 B: 'model' 对应的是一个 nn.Module 对象 (VINT 官方发布的某些权重是这样的)
        # 需要调用 .state_dict() 提取参数
        logger.info("Checkpoint contains model object, extracting state_dict...")
        state_dict = raw_obj.state_dict()
    else:
        # 情况 C: 尝试直接作为 dict 处理
        state_dict = raw_obj

    # 处理可能存在的 'state_dict' 或 'model_state_dict' 嵌套键
    if isinstance(state_dict, dict):
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        elif 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']

    if not isinstance(state_dict, dict):
        raise ValueError(f"Unable to extract state_dict from checkpoint. Got type: {type(state_dict)}")

    new_state_dict = {}
    
    # 筛选并重命名权重
    for key, value in state_dict.items():
        # 1. 加载 EfficientNet 部分 (obs_encoder)
        if key.startswith('obs_encoder.'):
            # 移除前缀 'obs_encoder.' -> 对应 self.backbone
            new_key = key.replace('obs_encoder.', 'backbone.')
            new_state_dict[new_key] = value
            
        # 2. 加载压缩层 (compress_obs_enc)
        elif key.startswith('compress_obs_enc.'):
            # 移除前缀 -> 对应 self.compress_layer
            new_key = key.replace('compress_obs_enc.', 'compress_layer.')
            new_state_dict[new_key] = value
            
    # 加载权重
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    
    logger.info(f"VINT weights loaded from {checkpoint_path}")
    logger.info(f"Loaded {len(new_state_dict)} weight keys")
    if len(missing) > 0:
        logger.warning(f"Missing keys: {len(missing)}")
        logger.debug(f"Missing keys: {missing[:10]}...")  # 只显示前10个
    if len(unexpected) > 0:
        logger.warning(f"Unexpected keys: {len(unexpected)}")
        logger.debug(f"Unexpected keys: {unexpected[:10]}...")
    
    return model


class DepthEncoder(nn.Module):
    """
    基于 ResNet-18 的深度编码器
    
    使用修改首层的 ResNet-18，将第一层卷积从 3 通道改为 1 通道，
    并利用 ImageNet 预训练权重加速收敛。
    """
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        # 1. 加载标准 ResNet18
        resnet = models.resnet18(weights='IMAGENET1K_V1')
        
        # 2. ★关键修改：将第一层卷积 (Conv2d) 从 3通道 改为 1通道
        # 为了不浪费预训练权重，我们将原 RGB 权重的均值赋值给单通道
        original_conv1 = resnet.conv1
        
        # 获取 ResNet 的所有层（去掉最后的 FC 层）
        backbone_layers = list(resnet.children())[:-1]
        
        # 创建新的单通道卷积
        new_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # 3. 权重融合初始化 (这是工程上的 Trick)
        with torch.no_grad():
            # 形状是 (64, 3, 7, 7) -> sum -> (64, 1, 7, 7)
            # 这样初始化的网络依然能保持一定的边缘提取能力
            new_conv1.weight[:] = original_conv1.weight.sum(dim=1, keepdim=True)
        
        # 替换第一层
        backbone_layers[0] = new_conv1
        
        # 构建 backbone（去掉最后的 FC 层）
        self.backbone = nn.Sequential(*backbone_layers)
        
        # 4. 投影到你的 hidden_dim
        self.proj = nn.Sequential(
            nn.Linear(512, hidden_dim),  # ResNet18 输出是 512
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, depth_img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            depth_img: (B, 1, H, W) 深度图
        
        Returns:
            feat: (B, hidden_dim) 深度特征
        """
        feat = self.backbone(depth_img)  # (B, 512, 1, 1)
        feat = torch.flatten(feat, 1)    # (B, 512)
        return self.proj(feat)

class SinusoidalPositionEmbedding(nn.Module):
    """标准的正弦位置编码"""
    def __init__(self, hidden_dim: int, max_position: int = 100):
        super().__init__()
        pe = torch.zeros(max_position, hidden_dim)
        position = torch.arange(0, max_position, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, Seq_Len, Dim)
        seq_len = x.size(1)
        return x + self.pe[:seq_len, :].unsqueeze(0)

class UnifiedVINTEncoder(nn.Module):
    """
    Unified VINT Encoder (SOTA Version for Diffusion Policy)
    
    功能：
    将多模态输入 (RGB, Depth, Language, History) 编码为统一维度的 Token 序列，
    供下游 Diffusion Policy 的 Cross-Attention 使用。
    
    ⚠️ 重要预处理要求：
    1. 图像归一化：输入 RGB 图像必须经过 ImageNet 标准化
       mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    2. 分辨率：VINT 在 85x64 (宽x高) 上训练，其他分辨率可用但特征分布可能偏移
    3. 权重加载：自动从配置的 checkpoint_path 加载 VINT 预训练权重
    """
    
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        
        # 配置参数
        vint_conf = config.model.vint_encoder
        self.hidden_dim = vint_conf.hidden_dim          # e.g., 512 (VINT 默认是 512)
        self.num_skills = vint_conf.get('num_skills', 10)
        self.num_angles = vint_conf.get('num_angles', 10)
        
        # 1. 视觉骨干 (Visual Backbone) - 使用 VINT 的 EfficientNet-B0
        # 注意：VINTVisualBackbone 已经包含了压缩层，输出维度是 hidden_dim
        vint_checkpoint_path = vint_conf.get('checkpoint_path', 'model/vint.pth')
        self.visual_backbone = VINTVisualBackbone(
            model_name='efficientnet-b0',
            encoding_size=self.hidden_dim
        )
        
        # 加载 VINT 预训练权重
        try:
            load_vint_weights(self.visual_backbone, vint_checkpoint_path)
        except Exception as e:
            logger.warning(f"Failed to load VINT weights from {vint_checkpoint_path}: {e}")
            logger.warning("Continuing with randomly initialized weights.")
        
        # 配置微调策略
        fine_tune_layers = vint_conf.get('fine_tune_last_n_layers', 0)
        # 使用辅助函数配置 backbone 的解冻策略
        self._configure_backbone_tuning(self.visual_backbone.backbone, fine_tune_layers)
        
        # 单独处理压缩层的解冻（因为辅助函数只处理了 backbone）
        if fine_tune_layers != 0:
            # 如果解冻了部分层，通常也需要解冻压缩层以便微调
            for param in self.visual_backbone.compress_layer.parameters():
                param.requires_grad = True
            logger.info("VINT compress_layer 已解冻以便微调。")
        
        # 计算 Backbone 输出通道数与空间分辨率
        with torch.no_grad():
            input_h = config.model.visual_encoder.get('input_height', 224)
            input_w = config.model.visual_encoder.get('input_width', 224)
            dummy = torch.randn(1, 3, input_h, input_w)
            feat = self.visual_backbone(dummy, return_spatial=True)
            # VINTVisualBackbone 输出已经是 (B, hidden_dim, H, W)
            self.vis_out_dim = feat.shape[1]  # 应该是 hidden_dim
            self.feat_h = feat.shape[2]
            self.feat_w = feat.shape[3]
            self.num_patches = self.feat_h * self.feat_w
            logger.info(f"Visual backbone feature dim: {self.vis_out_dim}, shape: {feat.shape}")
            logger.info(f"Input resolution: {input_h}x{input_w}, Feature map: {self.feat_h}x{self.feat_w}")
        
        # 可学习空间位置编码
        self.spatial_pos_emb = nn.Parameter(torch.zeros(1, self.num_patches, self.hidden_dim))
        nn.init.trunc_normal_(self.spatial_pos_emb, std=0.02)
        self._pos_interp_warned = False

        # 2. 视觉投影层 (Spatial Flatten + Projection)
        # 注意：VINTVisualBackbone 已经输出 hidden_dim 维度，所以这里只需要 LayerNorm + GELU
        # 如果 vis_out_dim == hidden_dim，则不需要 Linear 投影
        if self.vis_out_dim == self.hidden_dim:
            self.visual_proj = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.GELU()
            )
        else:
            # 如果维度不匹配（不应该发生），保留 Linear 投影
            self.visual_proj = nn.Sequential(
                nn.LayerNorm(self.vis_out_dim),
                nn.Linear(self.vis_out_dim, self.hidden_dim),
                nn.GELU()
            )
        
        # 3. 深度编码器 (Depth Encoder) - 使用修改首层的 ResNet-18
        # 使用 ImageNet 预训练权重，将第一层从 3 通道改为 1 通道
        self.depth_encoder = DepthEncoder(hidden_dim=self.hidden_dim)

        # 4. 技能与角度嵌入
        self.skill_emb = nn.Embedding(self.num_skills, self.hidden_dim)
        self.angle_emb = nn.Embedding(self.num_angles, self.hidden_dim)

        # 5. 历史编码器 (History Transformer)
        self.history_pos_emb = SinusoidalPositionEmbedding(self.hidden_dim)
        self.history_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=4,
                dim_feedforward=self.hidden_dim * 2,
                dropout=0.1,
                batch_first=True,
                norm_first=True # Pre-Norm 通常更稳定
            ),
            num_layers=2 # 轻量级处理即可
        )
        
        # 6. 历史线性投影
        # 注意：VINTVisualBackbone 输出已经是 hidden_dim，所以这里只需要 LayerNorm
        if self.vis_out_dim == self.hidden_dim:
            self.history_proj = nn.LayerNorm(self.hidden_dim)
        else:
            # 如果维度不匹配（不应该发生），保留 Linear 投影
            self.history_proj = nn.Sequential(
                nn.LayerNorm(self.vis_out_dim),
                nn.Linear(self.vis_out_dim, self.hidden_dim)
            )

        # 7. 语义流 (Semantic Stream) - CLIP ViT-B/32
        # 专门处理高分辨率图像，提取细粒度语义特征
        semantic_conf = vint_conf.get('semantic_stream', {})
        use_semantic_stream = semantic_conf.get('enabled', True)
        
        if use_semantic_stream:
            # 使用 CLIP ViT-B/32 (LAION-2B 预训练)
            semantic_backbone_name = semantic_conf.get('backbone', 'vit_base_patch32_clip_224.laion2b')
            try:
                self.semantic_backbone = timm.create_model(
                    semantic_backbone_name,
                    pretrained=True,
                    num_classes=0  # 移除分类头
                )
                # CLIP ViT-B/32 的特征维度通常是 768
                sem_feat_dim = self.semantic_backbone.num_features
                logger.info(f"Semantic backbone loaded: {semantic_backbone_name}, feature dim: {sem_feat_dim}")
            except Exception as e:
                logger.warning(f"Failed to load semantic backbone {semantic_backbone_name}: {e}")
                logger.warning("Falling back to ResNet50")
                self.semantic_backbone = timm.create_model(
                    'resnet50',
                    pretrained=True,
                    num_classes=0
                )
                sem_feat_dim = self.semantic_backbone.num_features  # 2048 for ResNet50
            
            # 语义投影层：将语义特征映射到 hidden_dim
            self.semantic_proj = nn.Sequential(
                nn.Linear(sem_feat_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU()
            )
            
            # 配置语义backbone的冻结策略
            freeze_semantic = semantic_conf.get('freeze_backbone', True)
            if freeze_semantic:
                for param in self.semantic_backbone.parameters():
                    param.requires_grad = False
                logger.info("Semantic backbone 已冻结。")
            else:
                logger.info("Semantic backbone 已解冻，允许微调。")
        else:
            self.semantic_backbone = None
            self.semantic_proj = None
            logger.info("语义流已禁用。")

        # 8. 模态类型嵌入 (Type Embeddings)
        # 更新为7种类型：0: Nav Image, 1: Depth, 2: History, 3: Landmark, 4: Skill, 5: Angle, 6: Semantic Obs
        self.token_type_emb = nn.Embedding(7, self.hidden_dim)
        # 0: Navigation stream tokens (VINT), 1: Depth, 2: History, 3: Landmark, 4: Skill, 5: Angle, 6: Semantic observation tokens

    def forward(self, 
                obs_rgb: torch.Tensor = None,          # (B, 3, H, W) ImageNet归一化，向后兼容
                obs_rgb_nav: torch.Tensor = None,     # (B, 3, 384, 384) ImageNet归一化，给VINT用
                obs_rgb_sem: torch.Tensor = None,     # (B, 3, 384, 384) CLIP归一化，给CLIP用
                obs_depth: torch.Tensor = None,        # (B, 1, H, W)
                skill: torch.Tensor = None,            # (B,)
                angle: torch.Tensor = None,            # (B,)
                landmark_rgb: Optional[torch.Tensor] = None, # (B, 3, 224, 224) CLIP归一化
                history_rgb: Optional[torch.Tensor] = None,   # (B, T_hist, 3, H, W)
                ) -> torch.Tensor:
        """
        将多模态输入编码为统一维度的 Token 序列（双流架构）。
        
        ⚠️ 重要：输入图像归一化要求
        - obs_rgb_nav: ImageNet归一化 (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        - obs_rgb_sem: CLIP归一化 (mean=[0.481, 0.457, 0.408], std=[0.268, 0.261, 0.275])
        - landmark_rgb: CLIP归一化，已224x224
        - VINT 在 85x64 分辨率上训练，模型内部会自动缩放到该分辨率
        
        向后兼容：如果只提供obs_rgb，将同时用于导航流和语义流（使用ImageNet归一化）
        
        Returns:
            out_context: (B, Total_Seq_Len, Hidden_Dim) 
            这个序列将直接作为 Cross-Attention 的 Key/Value
        """
        # 向后兼容：如果只提供了obs_rgb，同时用于两个流
        if obs_rgb is not None:
            obs_rgb_nav = obs_rgb
            obs_rgb_sem = obs_rgb  # 注意：这种情况下语义流也使用ImageNet归一化，可能不是最优
        
        if obs_rgb_nav is None:
            raise ValueError("必须提供 obs_rgb_nav 或 obs_rgb")
        if obs_rgb_sem is None:
            obs_rgb_sem = obs_rgb_nav  # 向后兼容
        
        B = obs_rgb_nav.shape[0]
        device = obs_rgb_nav.device
        all_tokens = []
        
        # ==================== 流 1: 导航流 (VINT) ====================
        # 将高分辨率图像缩放到VINT训练分辨率 (64, 85)
        obs_nav_input = F.interpolate(
            obs_rgb_nav, size=(64, 85), mode='bilinear', align_corners=False
        )
        # VINTVisualBackbone 提取: (B, hidden_dim, H_feat, W_feat)
        nav_feat_map = self.visual_backbone(obs_nav_input, return_spatial=True)
        # Flatten spatial dims: (B, H*W, hidden_dim)
        nav_tokens = nav_feat_map.flatten(2).transpose(1, 2)
        # Project: (B, H*W, Hidden_Dim) - 主要是 LayerNorm + GELU
        nav_tokens = self.visual_proj(nav_tokens)
        # Add spatial positional embedding (with interpolation for resolution mismatch)
        B_nav, N_nav, _ = nav_tokens.shape
        if N_nav == self.num_patches:
            pos_emb = self.spatial_pos_emb
        else:
            if not self._pos_interp_warned:
                logger.warning(
                    f"Navigation token count {N_nav} differs from training grid {self.num_patches}; "
                    "interpolating positional embeddings."
                )
                self._pos_interp_warned = True
            curr_h, curr_w = nav_feat_map.shape[2], nav_feat_map.shape[3]
            pos_emb = self._resize_spatial_pos_emb(curr_h, curr_w, nav_tokens.device)
        nav_tokens = nav_tokens + pos_emb
        # Add Type Emb (Type 0: Navigation stream)
        nav_tokens += self.token_type_emb(torch.tensor(0, device=device))
        all_tokens.append(nav_tokens)
        
        # ==================== 流 2: 语义流 (CLIP) ====================
        if self.semantic_backbone is not None:
            # 将高分辨率图像缩放到CLIP输入分辨率 (224, 224)
            obs_sem_input = F.interpolate(
                obs_rgb_sem, size=(224, 224), mode='bilinear', align_corners=False
            )
            # CLIP ViT 提取特征: (B, 768, H_patch, W_patch) 或 (B, 50, 768)
            sem_feat = self.semantic_backbone.forward_features(obs_sem_input)
            
            # 处理不同的输出格式
            if sem_feat.dim() == 4:
                # 空间特征图: (B, C, H, W) -> (B, H*W, C)
                sem_tokens = sem_feat.flatten(2).transpose(1, 2)
            elif sem_feat.dim() == 3:
                # 已经是token格式: (B, N, C)
                sem_tokens = sem_feat
            else:
                # 全局特征: (B, C) -> (B, 1, C)
                sem_tokens = sem_feat.unsqueeze(1)
            
            # 投影到hidden_dim: (B, N, 768) -> (B, N, 512)
            sem_tokens = self.semantic_proj(sem_tokens)
            # Add Type Emb (Type 6: Semantic observation)
            sem_tokens += self.token_type_emb(torch.tensor(6, device=device))
            all_tokens.append(sem_tokens)
        
        # --- 2. 深度特征 (Global Token) ---
        depth_token = self.depth_encoder(obs_depth).unsqueeze(1) # (B, 1, Hidden_Dim)
        depth_token += self.token_type_emb(torch.tensor(1, device=device))
        all_tokens.append(depth_token)
        
        # --- 3. 技能特征 (Skill Token) ---
        skill_token = self.skill_emb(skill.long()).unsqueeze(1)
        skill_token += self.token_type_emb(torch.tensor(4, device=device))
        all_tokens.append(skill_token)

        # --- 4. 角度特征 (Angle Token) ---
        angle_token = self.angle_emb(angle.long()).unsqueeze(1)
        angle_token += self.token_type_emb(torch.tensor(5, device=device))
        all_tokens.append(angle_token)
        
        # --- 5. 参照物特征 (Landmark Token) - 使用语义流 ---
        if landmark_rgb is not None:
            if self.semantic_backbone is not None:
                # 使用语义流处理参照物（已经是224x224，CLIP归一化）
                lm_feat = self.semantic_backbone.forward_features(landmark_rgb)
                
                # 处理不同的输出格式
                if lm_feat.dim() == 4:
                    # 空间特征图: (B, C, H, W) -> 全局平均池化
                    lm_token = lm_feat.mean(dim=[2, 3])  # (B, C)
                elif lm_feat.dim() == 3:
                    # Token格式: (B, N, C) -> 平均池化
                    lm_token = lm_feat.mean(dim=1)  # (B, C)
                else:
                    # 已经是全局特征: (B, C)
                    lm_token = lm_feat
                
                # 投影到hidden_dim并添加batch维度: (B, C) -> (B, 1, hidden_dim)
                lm_token = self.semantic_proj(lm_token).unsqueeze(1)
            else:
                # 如果没有语义流，回退到使用导航流（向后兼容）
                obs_nav_lm = F.interpolate(
                    landmark_rgb, size=(64, 85), mode='bilinear', align_corners=False
                )
                lm_feat_map = self.visual_backbone(obs_nav_lm, return_spatial=True)
                lm_tokens = lm_feat_map.flatten(2).transpose(1, 2)
                lm_tokens = self.visual_proj(lm_tokens)
                lm_token = lm_tokens.mean(dim=1, keepdim=True)
            
            # Add Type Emb (Type 3: Landmark)
            lm_token += self.token_type_emb(torch.tensor(3, device=device))
            all_tokens.append(lm_token)
        # --- 6. 历史特征 (History Tokens) - 使用导航流 ---
        if history_rgb is not None:
            # (B, T, 3, H, W) -> (B*T, 3, H, W)
            T_hist = history_rgb.shape[1]
            hist_flat = history_rgb.view(-1, 3, *history_rgb.shape[-2:])
            
            # 缩放到VINT分辨率
            hist_flat = F.interpolate(
                hist_flat, size=(64, 85), mode='bilinear', align_corners=False
            )

            # 使用 torch.no_grad() 而不是手动切换 eval/train 模式
            # 这样可以避免 DDP 训练中 BatchNorm 统计量不同步的问题
            # 如果历史特征需要梯度，可以移除 no_grad()，但保持训练模式不变
            with torch.no_grad():
                # 使用全局特征（return_spatial=False）因为不需要历史的空间细节
                hist_vec = self.visual_backbone(hist_flat, return_spatial=False) # (B*T, hidden_dim)

            # 历史投影：如果 hidden_dim 已经匹配，只需要 LayerNorm
            hist_vec = self.history_proj(hist_vec)
            
            hist_tokens = hist_vec.view(B, T_hist, self.hidden_dim)
            # Add Pos Emb
            hist_tokens = self.history_pos_emb(hist_tokens)
            # Contextualize with Transformer
            hist_tokens = self.history_transformer(hist_tokens)
            
            hist_tokens += self.token_type_emb(torch.tensor(2, device=device))
            all_tokens.append(hist_tokens)
            
        # --- 6. 拼接所有 Tokens ---
        # Output: (B, N_total, Hidden_Dim)
        out_context = torch.cat(all_tokens, dim=1)
        
        return out_context

    def _configure_backbone_tuning(self, backbone: nn.Module, fine_tune_last_n_layers: int = 0) -> None:
        """
        配置视觉 Backbone 的微调策略。
        
        支持多种 backbone 架构：
        - EfficientNet (efficientnet_pytorch): 使用 _blocks 属性
        - timm 模型: 使用 blocks 或 stages 属性
        - 其他: 使用 children() 方法

        Args:
            backbone: 视觉骨干网络（可以是 EfficientNet 或其他架构）
            fine_tune_last_n_layers:
                -1 -> 全部解冻
                 0 -> 全部冻结
                >0 -> 仅解冻最后 N 个主要模块
        """
        if fine_tune_last_n_layers == -1:
            for param in backbone.parameters():
                param.requires_grad = True
            logger.info("Backbone 设置为全量微调。")
            return

        # 先冻结全部参数
        for param in backbone.parameters():
            param.requires_grad = False

        if fine_tune_last_n_layers == 0:
            logger.info("Backbone 已完全冻结。")
            return

        # 尝试不同的模块结构（适配不同的 backbone 实现）
        module_list = None
        if hasattr(backbone, '_blocks'):
            # EfficientNet (efficientnet_pytorch) 使用 _blocks
            module_list = list(backbone._blocks)
        elif hasattr(backbone, 'blocks'):
            # timm 模型通常使用 blocks
            module_list = list(backbone.blocks)
        elif hasattr(backbone, 'stages'):
            # ResNet 等使用 stages
            module_list = list(backbone.stages)
        else:
            # 其他情况：使用 children() 方法
            module_list = list(backbone.children())

        fine_tune_last_n_layers = min(fine_tune_last_n_layers, len(module_list))
        if fine_tune_last_n_layers == 0:
            logger.warning("未找到可解冻的模块，保持全冻结。")
            return

        for module in module_list[-fine_tune_last_n_layers:]:
            for param in module.parameters():
                param.requires_grad = True

        logger.info(f"已解冻 Backbone 的最后 {fine_tune_last_n_layers} 个模块。")

    def _resize_spatial_pos_emb(self, target_h: int, target_w: int, device: torch.device) -> torch.Tensor:
        """
        将可学习的位置编码插值到指定的空间尺寸后再展平。
        """
        pos_emb_2d = self.spatial_pos_emb.transpose(1, 2).view(1, self.hidden_dim, self.feat_h, self.feat_w)
        pos_emb_2d = pos_emb_2d.to(device)
        resized = F.interpolate(
            pos_emb_2d,
            size=(target_h, target_w),
            mode='bicubic',
            align_corners=False
        )
        return resized.flatten(2).transpose(1, 2)