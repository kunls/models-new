import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==========================================
# 1. 辅助模块 (Helper Modules)
# ==========================================

class SinusoidalPosEmb(nn.Module):
    """扩散模型必备的时间步位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class Downsample1d(nn.Module):
    """使用卷积进行下采样 (T -> T/2)"""
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)

class Upsample1d(nn.Module):
    """使用插值+卷积进行上采样 (T -> T*2)"""
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, padding=1)

    def forward(self, x):
        # 强制上采样到2倍，确保维度对齐
        x = F.interpolate(x, scale_factor=2.0, mode="linear")
        return self.conv(x)

class ResidualBlock1D(nn.Module):
    """带有 FiLM 时间调制的 1D 残差块"""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(time_emb_dim, out_channels * 2)
        )
        
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.Mish(),
        )
        
        self.block2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.Mish(),
        )
        
        # 残差连接的通道对齐
        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x, t):
        # x: (B, C, T)
        # t: (B, time_emb_dim)
        
        h = self.block1(x)
        
        # FiLM 调制
        time_emb = self.time_mlp(t)  # (B, out_channels * 2)
        time_emb = time_emb.unsqueeze(-1)  # (B, out_channels * 2, 1)
        scale, shift = time_emb.chunk(2, dim=1)
        h = h * (1 + scale) + shift
        
        h = self.block2(h)
        return h + self.residual_conv(x)

class CrossAttentionBlock1D(nn.Module):
    """
    标准 Transformer Block (Pre-Norm) 形式的 1D 交叉注意力。
    结构: x -> LN -> CrossAttn -> Add -> LN -> FFN -> Add
    """
    def __init__(
        self,
        dim,
        context_dim,
        num_heads=4,
        dropout=0.0,
        expansion_ratio=4,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = dim * expansion_ratio
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

        self.context_proj = (
            nn.Linear(context_dim, dim) if context_dim != dim else nn.Identity()
        )

    def forward(self, x, context):
        """
        Args:
            x: (B, C, T) 轨迹特征
            context: (B, L, context_dim) 条件特征
        """
        x_seq = x.permute(0, 2, 1)  # (B, T, C)
        context = self.context_proj(context)  # (B, L, C)

        attn_out, _ = self.attn(self.norm1(x_seq), context, context)
        x_seq = x_seq + attn_out

        ffn_out = self.ffn(self.norm2(x_seq))
        x_seq = x_seq + ffn_out
        return x_seq.permute(0, 2, 1)

# ==========================================
# 2. 主网络架构 (Main Architecture)
# ==========================================

class ConditionalUnet1D(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        # 从 config 获取参数，这里为了演示给默认值
        self.action_dim = getattr(config.data, 'action_dim', 3) 
        self.traj_len = getattr(config.data, 'trajectory_length', 20)
        
        # Cross-attention 的输入维度 (即 VINT/CLIP feature 的维度)
        self.cond_dim = getattr(config.model.vint_encoder, 'hidden_dim', 512) 
        
        base_dim = 128 # 基础通道数
        time_dim = base_dim * 4

        # 1. 时间编码
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, time_dim),
            nn.Mish(),
            nn.Linear(time_dim, time_dim),
        )

        # 2. Encoder (Downsampling path)
        # Level 1
        self.inc = ResidualBlock1D(self.action_dim, base_dim, time_dim)
        self.enc1_attn = CrossAttentionBlock1D(
            dim=base_dim,
            context_dim=self.cond_dim,
            num_heads=4,
            dropout=0.1,
        )
        self.down1 = Downsample1d(base_dim)
        
        # Level 2
        self.enc2 = ResidualBlock1D(base_dim, base_dim * 2, time_dim)
        self.enc2_attn = CrossAttentionBlock1D(
            dim=base_dim * 2,
            context_dim=self.cond_dim,
            num_heads=8,
            dropout=0.1,
        )
        self.down2 = Downsample1d(base_dim * 2)
        
        # 3. Bottleneck (特征处理最深处，T最小)
        # 输入 T=5 (如果原始 T=20)
        self.bot1 = ResidualBlock1D(base_dim * 2, base_dim * 4, time_dim)
        
        # ★★★ 关键：在此处注入 VLM/Visual 语义信息 ★★★
        self.mid_attn = CrossAttentionBlock1D(
            dim=base_dim * 4,
            context_dim=self.cond_dim,
            num_heads=8,
            dropout=0.1,
        )
        
        self.bot2 = ResidualBlock1D(base_dim * 4, base_dim * 4, time_dim)

        # 4. Decoder (Upsampling path)
        self.up2 = Upsample1d(base_dim * 4)
        # Cat base_dim*2 (from enc2) + base_dim*4 (from up2) -> base_dim*6 input
        self.dec2 = ResidualBlock1D(base_dim * 6, base_dim * 2, time_dim)
        self.dec2_attn = CrossAttentionBlock1D(
            dim=base_dim * 2,
            context_dim=self.cond_dim,
            num_heads=8,
            dropout=0.1,
        )
        
        self.up1 = Upsample1d(base_dim * 2)
        # Cat base_dim (from inc) + base_dim*2 (from up1) -> base_dim*3 input
        self.dec1 = ResidualBlock1D(base_dim * 3, base_dim, time_dim)
        self.dec1_attn = CrossAttentionBlock1D(
            dim=base_dim,
            context_dim=self.cond_dim,
            num_heads=4,
            dropout=0.1,
        )

        # 5. Output
        self.out_conv = nn.Conv1d(base_dim, self.action_dim, 1)

    def forward(self, sample, timestep, encoder_hidden_states):
        """
        Args:
            sample: (B, T, 3) 噪声轨迹
            timestep: (B,) 时间步
            encoder_hidden_states: (B, L, cond_dim) 多模态条件特征
        """
        # 1. 处理输入: (B, T, C) -> (B, C, T)
        x = sample.permute(0, 2, 1)
        
        # 2. 时间步嵌入
        t = self.time_mlp(timestep)

        # 3. Downsampling Path (Encoder)
        # Level 1
        x1 = self.inc(x, t)        # (B, 128, 20)
        x1 = self.enc1_attn(x1, encoder_hidden_states)
        h1 = self.down1(x1)        # (B, 128, 10)
        
        # Level 2
        x2 = self.enc2(h1, t)      # (B, 256, 10)
        x2 = self.enc2_attn(x2, encoder_hidden_states)
        h2 = self.down2(x2)        # (B, 256, 5)

        # 4. Bottleneck (Cross-Attention)
        mid = self.bot1(h2, t)     # (B, 512, 5)
        # 注入 VLM 语义
        mid = self.mid_attn(mid, encoder_hidden_states) 
        mid = self.bot2(mid, t)    # (B, 512, 5)

        # 5. Upsampling Path (Decoder with Skip Connections)
        # Level 2 Up
        u2 = self.up2(mid)         # (B, 512, 10)
        # Skip connection from x2
        # 确保维度匹配 (处理奇数长度的边界情况)
        if u2.shape[2] != x2.shape[2]:
            u2 = u2[:, :, :x2.shape[2]]
        u2 = torch.cat((u2, x2), dim=1) # (B, 512+256, 10)
        dec2 = self.dec2(u2, t)         # (B, 256, 10)
        dec2 = self.dec2_attn(dec2, encoder_hidden_states)
        
        # Level 1 Up
        u1 = self.up1(dec2)             # (B, 256, 20)
        # Skip connection from x1
        if u1.shape[2] != x1.shape[2]:
            u1 = u1[:, :, :x1.shape[2]]
        u1 = torch.cat((u1, x1), dim=1) # (B, 256+128, 20)
        dec1 = self.dec1(u1, t)         # (B, 128, 20)
        dec1 = self.dec1_attn(dec1, encoder_hidden_states)

        # 6. Output
        out = self.out_conv(dec1)       # (B, 3, 20)
        
        # 还原形状 (B, T, C)
        return out.permute(0, 2, 1)

# ==========================================
# 测试代码 (Validation)
# ==========================================
if __name__ == "__main__":
    # 模拟 Config 对象
    class DummyConfig:
        class data:
            action_dim = 3
            trajectory_length = 20 # T
        class model:
            class vint_encoder:
                hidden_dim = 768 # 假设这是 CLIP+VINT 输出的维度

    config = DummyConfig()
    model = ConditionalUnet1D(config)
    
    # 模拟输入数据
    B = 4
    T = 20
    context_len = 6 # 6种条件 Token
    
    sample = torch.randn(B, T, 3) # (B, 20, 3)
    timestep = torch.randint(0, 100, (B,))
    encoder_hidden_states = torch.randn(B, context_len, 768) # (B, 6, 768)
    
    print(f"Model Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    try:
        output = model(sample, timestep, encoder_hidden_states)
        print(f"Input shape: {sample.shape}")
        print(f"Output shape: {output.shape}")
        assert output.shape == sample.shape
        print("✅ Test Passed: Shape matches perfectly.")
    except Exception as e:
        print(f"❌ Test Failed: {e}")