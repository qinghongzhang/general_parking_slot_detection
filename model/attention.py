"""注意力机制模块实现"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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
                 attention_type=None):  # attention_type: 'se', 'cbam', 'eca'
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
                 attention_type=None):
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
        
        # 使用带注意力机制的Bottleneck
        module_list = []
        for _ in range(depth):
            module_list.append(BottleneckWithAttention(
                hidden_channels,
                hidden_channels,
                shortcut,
                1.0,
                depthwise,
                act=act,
                norm=norm,
                attention_type=attention_type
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
    
    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.m(x_1)
        x = torch.cat((x_1, self.conv2(x)), dim=1)
        x = self.conv3(x)
        
        # 应用注意力机制
        if self.attention is not None:
            x = self.attention(x)
            
        return x