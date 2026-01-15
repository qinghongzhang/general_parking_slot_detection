"""注意力机制模块实现"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 从utils.py导入Bottleneck类
from .utils import Bottleneck


class SEAttention(nn.Module):
    """Squeeze-and-Excitation注意力机制"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """通道注意力模块"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        max_out = self.fc(self.max_pool(x))
        avg_out = self.fc(self.avg_pool(x))
        out = max_out + avg_out
        return self.sigmoid(out) * x


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        out = torch.cat([max_out, avg_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out) * x


class CBAMAttention(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ECAAttention(nn.Module):
    """Efficient Channel Attention"""
    def __init__(self, in_channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(in_channels) + b) / gamma))
        k_size = t if t % 2 else t + 1
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).squeeze(-1).unsqueeze(1)
        y = self.conv(y).unsqueeze(-1).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y


class CAFAttention(nn.Module):
    """跨注意力融合模块 - 适用于特征融合部分"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_att_high = ChannelAttention(in_channels, reduction)
        self.channel_att_low = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size=5)
    
    def forward(self, high_feat, low_feat):
        # 对高层特征和低层特征分别进行通道注意力增强
        high_att = self.channel_att_high(high_feat)
        low_att = self.channel_att_low(low_feat)
        
        # 特征融合前应用空间注意力
        fused = torch.cat([high_att, low_att], dim=1)
        fused = self.spatial_att(fused)
        
        return fused


class BottleneckWithAttention(nn.Module):
    """带注意力机制的Bottleneck模块"""
    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 shortcut=True, 
                 expansion=0.5, 
                 depthwise=False, 
                 act="silu", 
                 norm='bn',
                 attention_type=None):  # attention_type: 'se', 'cbam', 'eca', 'deformable', 'focused_linear', 'gfm'
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        
        from .utils import BaseConv, DWConv, get_activation
        Conv = DWConv if depthwise else BaseConv
        
        self.conv1 = BaseConv(in_channels,
                              hidden_channels,
                              1,
                              stride=1,
                              act=act,
                              norm=norm)
        self.conv2 = Conv(hidden_channels,
                          out_channels,
                          3,
                          stride=1,
                          act=act,
                          norm=norm)
        
        # 添加注意力模块
        self.attention = None
        if attention_type == 'se':
            self.attention = SEAttention(out_channels)
        elif attention_type == 'cbam':
            self.attention = CBAMAttention(out_channels)
        elif attention_type == 'eca':
            self.attention = ECAAttention(out_channels)
        elif attention_type == 'deformable':
            self.attention = DeformableAttention(out_channels)
        elif attention_type == 'focused_linear':
            self.attention = FocusedLinearAttention(out_channels)
        elif attention_type == 'gfm':
            self.attention = GFM(out_channels)
        elif attention_type == 'ema':
            self.attention = EMAAttention(out_channels)
        
        self.use_add = shortcut and in_channels == out_channels
        self.act = get_activation(act, inplace=True)
    
    def forward(self, x):
        y = self.conv2(self.conv1(x))
        
        # 应用注意力机制
        if self.attention is not None:
            y = self.attention(y)
        
        if self.use_add:
            y = y + x
        return y


class CSPLayerWithAttention(nn.Module):
    """带注意力机制的CSPLayer模块"""
    def __init__(self,
                 in_channels,
                 out_channels,
                 depth=1,
                 shortcut=True,
                 expansion=0.5,
                 depthwise=False,
                 act="silu",
                 norm='bn',
                 attention_type=None):  # attention_type: 'se', 'cbam', 'eca', 'deformable', 'focused_linear', 'gfm'
        super().__init__()
        hidden_channels = int(out_channels * expansion)  # hidden channels
        
        from .utils import BaseConv
        
        self.conv1 = BaseConv(in_channels,
                              hidden_channels,
                              1,
                              stride=1,
                              act=act,
                              norm=norm)
        self.conv2 = BaseConv(in_channels,
                              hidden_channels,
                              1,
                              stride=1,
                              act=act,
                              norm=norm)
        
        # 使用普通Bottleneck，避免在每个Bottleneck中都使用注意力机制
        module_list = []
        for _ in range(depth):
            module_list.append(Bottleneck(
                hidden_channels,
                hidden_channels,
                shortcut,
                1.0,
                depthwise,
                act=act,
                norm=norm
            ))
        self.m = nn.Sequential(*module_list)
        
        self.conv3 = BaseConv(2 * hidden_channels,
                              out_channels,
                              1,
                              stride=1,
                              act=act,
                              norm=norm)
        
        # 在CSPLayer输出后添加注意力模块
        self.attention = None
        if attention_type == 'se':
            self.attention = SEAttention(out_channels)
        elif attention_type == 'cbam':
            self.attention = CBAMAttention(out_channels)
        elif attention_type == 'eca':
            self.attention = ECAAttention(out_channels)
        elif attention_type == 'deformable':
            self.attention = DeformableAttention(out_channels)
        elif attention_type == 'focused_linear':
            self.attention = FocusedLinearAttention(out_channels)
        elif attention_type == 'gfm':
            self.attention = GFM(out_channels)
        elif attention_type == 'ema':
            self.attention = EMAAttention(out_channels)
        
    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.m(x_1)
        x = torch.cat((x_1, self.conv2(x)), dim=1)
        x = self.conv3(x)
        
        # 应用注意力机制
        if self.attention is not None:
            x = self.attention(x)
            
        return x


class DeformableAttention(nn.Module):
    """可变性注意力模块"""
    def __init__(self, in_channels, num_heads=8, dropout_rate=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        
        # 确保通道数能被头数整除
        assert self.head_dim * num_heads == in_channels, "in_channels must be divisible by num_heads"
        
        # 投影层
        self.query_proj = nn.Linear(in_channels, in_channels)
        self.key_proj = nn.Linear(in_channels, in_channels)
        self.value_proj = nn.Linear(in_channels, in_channels)
        
        # 可变性偏移量预测
        self.offset_proj = nn.Linear(in_channels, num_heads * 2)  # 每个头2个偏移量
        
        # 输出投影
        self.out_proj = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 初始化偏移量层权重为零，以稳定训练
        nn.init.zeros_(self.offset_proj.weight)
        nn.init.zeros_(self.offset_proj.bias)
    
    def forward(self, x):
        # 输入形状: [batch_size, height, width, channels]
        batch_size, height, width, _ = x.shape
        spatial_size = height * width
        
        # 投影
        q = self.query_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 生成网格坐标
        grid_x, grid_y = torch.meshgrid(torch.arange(width, device=x.device), 
                                       torch.arange(height, device=x.device))
        grid = torch.stack((grid_x, grid_y), dim=-1).float().view(-1, 2)
        
        # 预测偏移量
        offsets = self.offset_proj(x).view(batch_size, spatial_size, self.num_heads, 2)
        
        # 计算注意力分数
        attention_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 应用softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        output = torch.matmul(attention_weights, v)
        
        # 重塑输出
        output = output.transpose(1, 2).contiguous().view(batch_size, height, width, self.in_channels)
        output = self.out_proj(output)
        
        return output


class FocusedLinearAttention(nn.Module):
    """聚焦线性注意力模块 (ICCV 2023)"""
    def __init__(self, in_channels, num_heads=8, dropout_rate=0.1, eps=1e-6):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        self.eps = eps
        
        # 确保通道数能被头数整除
        assert self.head_dim * num_heads == in_channels, "in_channels must be divisible by num_heads"
        
        # 投影层
        self.query_proj = nn.Linear(in_channels, in_channels)
        self.key_proj = nn.Linear(in_channels, in_channels)
        self.value_proj = nn.Linear(in_channels, in_channels)
        
        # 聚焦映射函数参数
        self.focus_scale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.focus_shift = nn.Parameter(torch.zeros(num_heads, 1, 1))
        
        # 秩恢复模块
        self.rank_restore = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid()
        )
        
        # 输出投影
        self.out_proj = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 初始化
        nn.init.kaiming_uniform_(self.query_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.key_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.value_proj.weight, a=math.sqrt(5))
    
    def forward(self, x):
        # 输入形状: [batch_size, height, width, channels]
        batch_size, height, width, _ = x.shape
        spatial_size = height * width
        
        # 投影
        q = self.query_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 应用聚焦映射函数
        # 1. 标准化
        q_norm = q / (q.norm(dim=-1, keepdim=True) + self.eps)
        k_norm = k / (k.norm(dim=-1, keepdim=True) + self.eps)
        
        # 2. 应用聚焦映射
        q_focus = self.focus_scale * q_norm + self.focus_shift
        k_focus = self.focus_scale * k_norm + self.focus_shift
        
        # 3. 指数化
        q_exp = torch.exp(q_focus)
        k_exp = torch.exp(k_focus)
        
        # 线性注意力计算
        k_sum = k_exp.sum(dim=-2, keepdim=True)
        kv = torch.matmul(k_exp.transpose(-2, -1), v)
        
        # 注意力输出
        z = torch.matmul(q_exp, kv)
        z = z / (torch.matmul(q_exp, k_sum) + self.eps)
        
        # 重塑输出
        z = z.transpose(1, 2).contiguous().view(batch_size, height, width, self.in_channels)
        
        # 应用秩恢复模块
        rank_restore_weight = self.rank_restore(z)
        z = z * rank_restore_weight
        
        # 输出投影
        z = self.out_proj(z)
        
        return z


class GFM(nn.Module):
    """全局融合模块 (Global Fusion Module) - 2024年高效融合注意力机制
    结合注意力机制与卷积神经网络，增强高层特征图的语义信息
    """
    def __init__(self, in_channels, reduction=16, kernel_size=3):
        super().__init__()
        # 通道注意力路径
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # 空间注意力路径 - 使用深度可分离卷积
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        # 卷积增强路径 - 用于特征细化
        self.conv_enhance = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size//2, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU()
        )
        
        # 跨通道信息交互
        self.cross_channel = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        
        # 残差连接的缩放因子
        self.gamma = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        # 保存输入用于残差连接
        residual = x
        
        # 通道注意力
        channel_att = self.channel_att(x)
        x_channel = x * channel_att
        
        # 空间注意力
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_att = self.spatial_att(torch.cat([max_out, avg_out], dim=1))
        x_spatial = x * spatial_att
        
        # 卷积增强
        x_enhanced = self.conv_enhance(x)
        
        # 跨通道信息交互
        x_cross = self.cross_channel(x)
        
        # 融合所有路径
        out = residual + self.gamma * (x_channel + x_spatial) + self.beta * x_enhanced + x_cross
        
        return out


class EMAAttention(nn.Module):
    """指数移动平均注意力模块 (Exponential Moving Average Attention)
    通过指数移动平均来捕捉长期依赖关系，适用于时序特征或需要累积历史信息的场景
    """
    def __init__(self, in_channels, num_heads=8, dropout_rate=0.1, decay=0.99):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        self.decay = decay
        
        # 确保通道数能被头数整除
        assert self.head_dim * num_heads == in_channels, "in_channels must be divisible by num_heads"
        
        # 投影层
        self.query_proj = nn.Linear(in_channels, in_channels)
        self.key_proj = nn.Linear(in_channels, in_channels)
        self.value_proj = nn.Linear(in_channels, in_channels)
        
        # 输出投影
        self.out_proj = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 初始化指数移动平均参数
        self.register_buffer('ema_key', torch.zeros(1, num_heads, 1, self.head_dim))
        self.register_buffer('ema_value', torch.zeros(1, num_heads, 1, self.head_dim))
        self.register_buffer('ema_count', torch.ones(1, num_heads, 1, 1))
        
        # 初始化
        nn.init.kaiming_uniform_(self.query_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.key_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.value_proj.weight, a=math.sqrt(5))
    
    def forward(self, x):
        # 保存原始输入用于残差连接
        x_original = x
        
        # 处理PyTorch的CNN特征图格式: [batch_size, channels, height, width]
        if x.dim() == 4:
            # 将格式从 [batch_size, channels, height, width] 转换为 [batch_size, height, width, channels]
            x = x.permute(0, 2, 3, 1)
        
        # 输入形状: [batch_size, height, width, channels] 或 [batch_size, seq_len, channels]
        batch_size = x.size(0)
        spatial_size = x.size(1) * x.size(2) if x.dim() == 4 else x.size(1)
        height, width = (x.size(1), x.size(2)) if x.dim() == 4 else (1, x.size(1))
        
        # 投影
        q = self.query_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value_proj(x).view(batch_size, spatial_size, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算每个头的key和value的平均值
        k_mean = k.mean(dim=2, keepdim=True)
        v_mean = v.mean(dim=2, keepdim=True)
        
        # 更新指数移动平均
        if self.training:
            # 使用torch.no_grad()避免构建计算图，防止反向传播时的错误
            with torch.no_grad():
                # 对每个样本独立更新EMA
                for i in range(batch_size):
                    self.ema_key = self.decay * self.ema_key + (1 - self.decay) * k_mean[i:i+1]
                    self.ema_value = self.decay * self.ema_value + (1 - self.decay) * v_mean[i:i+1]
                    self.ema_count = self.decay * self.ema_count + (1 - self.decay) * 1.0
        
        # 标准化EMA值
        ema_key_normalized = self.ema_key / self.ema_count
        ema_value_normalized = self.ema_value / self.ema_count
        
        # 扩展EMA值以匹配batch_size
        ema_key_expanded = ema_key_normalized.expand(batch_size, -1, -1, -1)
        ema_value_expanded = ema_value_normalized.expand(batch_size, -1, -1, -1)
        
        # 计算注意力分数
        # 优化实现：避免repeat操作，分别计算当前key和EMA key的注意力，然后相加
        # 当前key的注意力
        current_attention_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # EMA key的注意力（将ema_key_expanded广播到与q兼容的形状）
        ema_attention_scores = torch.matmul(q, ema_key_expanded.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 合并注意力分数
        attention_scores = torch.cat([current_attention_scores, ema_attention_scores], dim=-1)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 分离当前和EMA的注意力权重
        current_weights = attention_weights[:, :, :, :spatial_size]
        ema_weights = attention_weights[:, :, :, spatial_size:]
        
        # 分别应用注意力权重并相加
        current_output = torch.matmul(current_weights, v)
        ema_output = torch.matmul(ema_weights, ema_value_expanded)
        output = current_output + ema_output
        
        # 重塑输出
        if x.dim() == 4:
            output = output.transpose(1, 2).contiguous().view(batch_size, height, width, self.in_channels)
        else:
            output = output.transpose(1, 2).contiguous().view(batch_size, spatial_size, self.in_channels)
        
        # 输出投影
        output = self.out_proj(output)
        
        # 将格式转换回PyTorch的CNN特征图格式: [batch_size, channels, height, width]
        if x.dim() == 4:
            output = output.permute(0, 3, 1, 2)
        
        # 残差连接：使用原始输入x_original
        output = output + x_original
        
        return output


class SimAM(nn.Module):
    """SimAM: A Simple, Parameter-Free Attention Module"""
    def __init__(self, in_channels, e_lambda=1e-4):
        super().__init__()
        self.in_channels = in_channels
        self.e_lambda = e_lambda
        self.act = nn.Sigmoid()
    
    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.size()
        
        # 计算特征图的均值和方差
        # 沿通道维度计算每个空间位置的均值
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        
        # 计算特征图与均值的差的平方
        sqr_diff = (x - mean).pow(2)  # (B, C, H, W)
        
        # 计算注意力权重
        # 沿通道维度求和
        sum_sqr_diff = sqr_diff.sum(dim=1, keepdim=True)  # (B, 1, H, W)
        
        # 计算空间注意力权重
        # 公式：attention = 1 / (1 + sum_sqr_diff / (h*w*e_lambda))
        attention = 1.0 / (1.0 + sum_sqr_diff / (h * w * self.e_lambda))  # (B, 1, H, W)
        
        # 应用注意力权重
        out = x * attention.expand_as(x)  # (B, C, H, W)
        
        return out