"""
Trajectory Scorer - Simplified Concatenation Implementation

基于特征拼接的轨迹打分器，适配VINT架构。
轨迹序列编码后与单一上下文向量拼接。
输入: (B, hidden_dim) 上下文向量 + (B, T, 3) 轨迹
输出: (B, 1) 分数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class TrajectoryScorer(nn.Module):
    """
    基于特征拼接的轨迹打分器 - 适配VINT架构
    
    核心设计：轨迹编码后与单一上下文向量拼接
    - 轨迹序列编码为 F_traj (B, hidden_dim)
    - 上下文向量 C_fused (B, hidden_dim)
    - 拼接后送入MLP打分头
    """
    
    def __init__(self, config: DictConfig):
        """
        初始化轨迹打分器
        
        Args:
            config: 配置对象
        """
        super().__init__()
        
        self.config = config
        scorer_config = config.model.scorer
        
        self.trajectory_length = config.data.trajectory_length
        self.action_dim = config.data.action_dim  # 3 for (x, y, yaw)
        self.feature_dim = config.data.feature_dim
        self.hidden_dim = scorer_config.hidden_dim
        self.num_layers = scorer_config.num_layers
        self.dropout = scorer_config.dropout
        
        logger.info(f"Initializing TrajectoryScorer with Feature Concatenation:")
        logger.info(f"  Trajectory length: {self.trajectory_length}")
        logger.info(f"  Action dim: {self.action_dim}")
        logger.info(f"  Feature dim: {self.feature_dim}")
        logger.info(f"  Hidden dim: {self.hidden_dim}")
        
        # 1. 轨迹编码器 - Transformer处理轨迹序列
        # 首先将轨迹投影到hidden_dim
        self.trajectory_input_projection = nn.Linear(self.action_dim, self.hidden_dim)
        
        # Transformer编码器（保留完整序列）
        traj_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=4,  # 注意力头数
            dim_feedforward=self.hidden_dim * 2,
            dropout=self.dropout,
            activation='relu',
            batch_first=True
        )
        self.trajectory_encoder = nn.TransformerEncoder(
            traj_encoder_layer, 
            num_layers=2  # 2层足够
        )
        
        # 2. 条件特征处理器 - 简化为线性投影
        # 现在condition_features是(B, feature_dim)，直接投影到hidden_dim
        self.condition_projector = nn.Linear(self.feature_dim, self.hidden_dim)
        
        # 3. 最终打分头 - 输入是拼接后的特征
        self.scoring_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),  # 拼接后的特征维度
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, 1)
        )
        
        # 输出激活 - sigmoid确保分数在[0,1]范围
        self.output_activation = nn.Sigmoid()
        
        logger.info("TrajectoryScorer (Feature Concatenation) initialized successfully")
    
    def forward(
        self, 
        condition_features: torch.Tensor, 
        trajectories: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播 - 使用特征拼接评分
        
        Args:
            condition_features: Token序列 shape=(B, seq_len, hidden_dim) 来自VINT编码器
            trajectories: 轨迹序列 shape=(B, T, 3)
            
        Returns:
            scores: 轨迹质量分数 shape=(B, 1)，范围[0,1]
        """
        batch_size = trajectories.shape[0]
        self._validate_forward_inputs(condition_features, trajectories, batch_size)
        
        # 步骤1: 轨迹编码
        # (B, T, 3) -> (B, T, hidden_dim)
        traj_projected = self.trajectory_input_projection(trajectories)
        traj_encoded = self.trajectory_encoder(traj_projected)  # (B, T, hidden_dim)
        
        # 步骤2: 条件投影 - 先对Token序列进行平均池化，然后投影
        # (B, seq_len, hidden_dim) -> (B, hidden_dim) -> (B, hidden_dim)
        condition_pooled = condition_features.mean(dim=1)  # 全局平均池化Token序列
        F_cond = self.condition_projector(condition_pooled)  # (B, hidden_dim)
        
        # 步骤3: 全局平均池化 - 聚合整条轨迹
        # (B, T, hidden_dim) -> (B, hidden_dim)
        F_traj = traj_encoded.mean(dim=1)  # 全局平均池化
        
        # 步骤4: 拼接轨迹特征和条件特征
        # (B, hidden_dim) + (B, hidden_dim) -> (B, hidden_dim*2)
        fused_features = torch.cat([F_traj, F_cond], dim=1)  # (B, hidden_dim*2)
        
        # 步骤5: 打分头
        raw_scores = self.scoring_head(fused_features)  # (B, 1)
        scores = self.output_activation(raw_scores)     # (B, 1) in [0,1]
        
        logger.debug(f"TrajectoryScorer output shape: {scores.shape}")
        logger.debug(f"Score range: [{scores.min().item():.3f}, {scores.max().item():.3f}]")
        
        return scores
    
    def _validate_forward_inputs(
        self, 
        condition_features: torch.Tensor, 
        trajectories: torch.Tensor, 
        batch_size: int
    ):
        """验证前向传播输入"""
        # 验证条件特征 - 现在是来自VINT编码器的Token序列
        if len(condition_features.shape) != 3:
            logger.error(f"Expected condition_features to have 3 dimensions, got {len(condition_features.shape)}")
            raise ValueError(f"Expected condition_features to have 3 dimensions")
            
        if condition_features.shape[0] != batch_size:
            logger.error(f"Condition batch size {condition_features.shape[0]} != expected {batch_size}")
            raise ValueError(f"Expected condition batch size {batch_size}")
        
        if condition_features.shape[2] != self.feature_dim:
            logger.error(f"Condition feature dim {condition_features.shape[2]} != expected {self.feature_dim}")
            raise ValueError(f"Expected condition feature dim {self.feature_dim}")
        
        expected_traj_shape = (batch_size, self.trajectory_length, self.action_dim)
        if trajectories.shape != expected_traj_shape:
            logger.error(f"Trajectory shape {trajectories.shape} != expected {expected_traj_shape}")
            raise ValueError(f"Expected trajectory shape {expected_traj_shape}")
    
    def score_batch(
        self,
        condition_features: torch.Tensor,
        trajectory_batch: torch.Tensor
    ) -> torch.Tensor:
        """
        批量评分多条轨迹（使用特征拼接）
        
        Args:
            condition_features: Token序列 shape=(B, seq_len, hidden_dim) 来自VINT编码器
            trajectory_batch: 轨迹批次 shape=(B, K, T, 3) - K条候选轨迹
            
        Returns:
            scores: 分数 shape=(B, K)
        """
        batch_size, num_candidates = trajectory_batch.shape[:2]
        
        # 验证输入形状
        if condition_features.shape[0] != batch_size:
            raise ValueError(f"Condition batch size mismatch: {condition_features.shape[0]} != {batch_size}")
        
        # 扩展条件特征以匹配轨迹候选数量
        # (B, seq_len, hidden_dim) -> (B, K, seq_len, hidden_dim) -> (B*K, seq_len, hidden_dim)
        expanded_conditions = condition_features.unsqueeze(1).expand(-1, num_candidates, -1, -1)
        flat_conditions = expanded_conditions.contiguous().view(batch_size * num_candidates, *condition_features.shape[1:])
        
        # 展平轨迹批次: (B, K, T, 3) -> (B*K, T, 3)
        flat_trajectories = trajectory_batch.view(batch_size * num_candidates, *trajectory_batch.shape[2:])
        
        # 批量评分: (B*K, T, 3) -> (B*K, 1)
        flat_scores = self.forward(flat_conditions, flat_trajectories)
        
        # 重塑回原形状: (B*K, 1) -> (B, K)
        scores = flat_scores.view(batch_size, num_candidates)
        
        return scores
    
    def select_best_trajectory(
        self,
        condition_features: torch.Tensor,
        trajectory_batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        从候选轨迹中选择最佳轨迹（使用特征拼接评分）
        
        Args:
            condition_features: Token序列 shape=(B, seq_len, hidden_dim) 来自VINT编码器
            trajectory_batch: 轨迹批次 shape=(B, K, T, 3)
            
        Returns:
            best_trajectories: 最佳轨迹 shape=(B, T, 3)
            best_scores: 最佳分数 shape=(B,)
        """
        scores = self.score_batch(condition_features, trajectory_batch)  # (B, K)
        best_indices = scores.argmax(dim=1)  # (B,)
        
        batch_size = trajectory_batch.shape[0]
        best_trajectories = trajectory_batch[torch.arange(batch_size), best_indices]  # (B, T, 3)
        best_scores = scores[torch.arange(batch_size), best_indices]  # (B,)
        
        return best_trajectories, best_scores
    
    def get_feature_similarity(
        self,
        condition_features: torch.Tensor,
        trajectories: torch.Tensor
    ) -> torch.Tensor:
        """
        获取特征相似度（替代注意力权重，用于可视化）
        
        Args:
            condition_features: Token序列 shape=(B, seq_len, hidden_dim) 来自VINT编码器
            trajectories: 轨迹序列 shape=(B, T, 3)
            
        Returns:
            similarities: 相似度 shape=(B, T)
                         表示轨迹每一步与上下文的相似度
        """
        batch_size = trajectories.shape[0]
        self._validate_forward_inputs(condition_features, trajectories, batch_size)
        
        # 对条件特征进行平均池化得到单一向量
        condition_pooled = condition_features.mean(dim=1)  # (B, hidden_dim)
        F_cond = self.condition_projector(condition_pooled)  # (B, hidden_dim)
        
        # 对轨迹进行编码
        traj_projected = self.trajectory_input_projection(trajectories)  # (B, T, 3) -> (B, T, hidden_dim)
        traj_encoded = self.trajectory_encoder(traj_projected)  # (B, T, hidden_dim)
        
        # 计算余弦相似度
        # F_cond: (B, hidden_dim) -> (B, 1, hidden_dim)
        # traj_encoded: (B, T, hidden_dim)
        F_cond_expanded = F_cond.unsqueeze(1)  # (B, 1, hidden_dim)
        
        # 余弦相似度计算
        similarities = F.cosine_similarity(
            F_cond_expanded, 
            traj_encoded, 
            dim=2
        )  # (B, T)
        
        return similarities
    
    def get_model_info(self) -> dict:
        """返回模型信息"""
        return {
            'architecture': 'Feature Concatenation',
            'trajectory_length': self.trajectory_length,
            'action_dim': self.action_dim,
            'feature_dim': self.feature_dim,
            'hidden_dim': self.hidden_dim,
            'trajectory_encoder_layers': 2,
            'total_params': sum(p.numel() for p in self.parameters()),
            'trainable_params': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
    
    def validate_input(
        self,
        condition_features: torch.Tensor,
        trajectories: torch.Tensor
    ) -> bool:
        """验证输入张量格式"""
        # 验证条件特征 - 现在是2D张量 (B, feature_dim)
        if not isinstance(condition_features, torch.Tensor) or condition_features.dim() != 2:
            logger.error("condition_features must be 2D tensor (B,D)")
            return False
        
        # 验证轨迹
        if not isinstance(trajectories, torch.Tensor) or trajectories.dim() != 3:
            logger.error("trajectories must be 3D tensor (B,T,3)")
            return False
        
        # 验证批次大小一致
        if condition_features.shape[0] != trajectories.shape[0]:
            logger.error("Batch sizes must match")
            return False
        
        return True
