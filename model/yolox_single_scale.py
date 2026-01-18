import torch
import math
import pdb
from torch import nn
from model.utils import *
from model.van import van
from model.utils import CSPDarknet as dark
from model.utils import CSPDarknet
from model.lightnet import light
from model.lightres import lightres
from model.attention import CBAMAttention, CSPLayerWithAttention, EMAAttention, ECAAttention


class YOLOX(nn.Module):
    """
    YOLOX model module. The module list is defined by create_yolov3_modules function.
    The network returns loss values from three YOLO layers during training
    and detection results during test.
    """

    def __init__(self, backbone=None, head=None):
        super().__init__()
        if backbone is None:
            backbone = YOLOPAFPN()
        if head is None:
            head = YOLOXHead(80)

        self.backbone = backbone
        self.head = head

    def forward(self, image):
        # fpn output content features of [dark3, dark4, dark5]

        fpn_outs = self.backbone(image)

        outputs = self.head(fpn_outs)

        return outputs


class YOLOPAFPN(nn.Module):
    """
    YOLOv3 model. Darknet 53 is the default backbone of this model.
    """

    def __init__(
        self,
        params,
        in_dim,
        depth=1.0,
        width=1.0,
        in_features=("dark3", "dark4", "dark5"),
        in_channels=[256, 512, 1024],
        depthwise=False,
        act="silu",
        expand_ratio=0.5,
        use_cam=False,
        attention_type='ema',  # 将默认注意力类型改为'ema'
        use_backbone_attention=False,  # 独立控制backbone注意力机制
        use_neck_attention=False,      # 独立控制neck注意力机制
    ):
        super().__init__()
        model_type = params.model_type
        fix_expand = params.fix_expand
        self.is_deploy = params.is_BNC

        if model_type in ['dark', 'default']:
            self.backbone = dark(in_dim, depth, width,
                                 depthwise=depthwise, act=act)
	# self.backbone = CSPDarknet(in_dim, depth, width,
            #                      depthwise=depthwise, act=act)
        elif model_type == 'van':
            self.backbone = van(width, in_chans=in_dim)
        elif model_type == 'light':
            self.backbone = light(width, True, #params.lightnet_with_act,
                                  in_chans=in_dim)
        elif model_type == 'lightres':
            self.backbone = lightres(width, False, #params.lightnet_with_act,
                                  in_chans=in_dim)
        else:
            raise NotImplementedError

        self.in_features = in_features
        self.in_channels = in_channels
        # 获取配置或使用默认值
        self.use_cam = getattr(params, 'use_cam', use_cam)
        self.attention_type = attention_type
        # 从params获取各组件注意力开关，如果没有则使用函数参数默认值
        # 强制使用传入的参数值，不进行额外的getattr获取
        self.use_backbone_attention = use_backbone_attention
        
        # 在__init__中初始化CBAM注意力模块，而不是在forward中动态创建
        # 这样thop.profile才能正确计算参数
        if self.use_backbone_attention:
            # 根据配置的in_channels初始化注意力模块
            scaled_channels = [int(c * width) for c in in_channels]
            if self.attention_type == 'cbam':
                self.cbam_x2 = CBAMAttention(scaled_channels[0])  # 对应dark3输出
                self.cbam_x1 = CBAMAttention(scaled_channels[1])  # 对应dark4输出
                self.cbam_x0 = CBAMAttention(scaled_channels[2])  # 对应dark5输出
            elif self.attention_type == 'ema':
                self.ema_x2 = EMAAttention(scaled_channels[0])  # 对应dark3输出
                self.ema_x1 = EMAAttention(scaled_channels[1])  # 对应dark4输出
                self.ema_x0 = EMAAttention(scaled_channels[2])  # 对应dark5输出
        self.use_neck_attention = use_neck_attention
        Conv = DWConv if depthwise else BaseConv
        
        # 添加注意力模块到backbone输出
        if self.use_backbone_attention:
            if self.attention_type == 'cbam':
                self.cbam_x2 = CBAMAttention(int(in_channels[0] * width))
                self.cbam_x1 = CBAMAttention(int(in_channels[1] * width))
                self.cbam_x0 = CBAMAttention(int(in_channels[2] * width))
            elif self.attention_type == 'ema':
                self.ema_x2 = EMAAttention(int(in_channels[0] * width))
                self.ema_x1 = EMAAttention(int(in_channels[1] * width))
                self.ema_x0 = EMAAttention(int(in_channels[2] * width))

        if params.upsample_type == 'bilinear': # SNPE 不支持 nearest
            self.upsample = nn.UpsamplingBilinear2d(scale_factor=2)
        else: # default
            self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.lateral_conv0 = BaseConv(int(in_channels[2] * width),
                                      int(in_channels[1] * width),
                                      1,
                                      1,
                                      act=act)
        if self.use_neck_attention:
            self.C3_p4 = CSPLayerWithAttention(
                int(2 * in_channels[1] * width),
                int(in_channels[1] * width),
                round(3 * depth),
                False,
                expansion=expand_ratio,
                depthwise=depthwise,
                act=act,
                attention_type=self.attention_type
            )  # cat with attention
        else:
            self.C3_p4 = CSPLayer(
                int(2 * in_channels[1] * width),
                int(in_channels[1] * width),
                round(3 * depth),
                False,
                expansion=expand_ratio,
                depthwise=depthwise,
                act=act,
            )  # cat

        self.reduce_conv1 = BaseConv(int(in_channels[1] * width),
                                     int(in_channels[0] * width),
                                     1,
                                     1,
                                     act=act)
        if self.use_neck_attention:
            self.C3_p3 = CSPLayerWithAttention(
                int(2 * in_channels[0] * width),
                int(in_channels[0] * width),
                round(3 * depth),
                False,
                expansion=1 if depthwise or fix_expand else expand_ratio,
                depthwise=depthwise,
                act=act,
                attention_type=self.attention_type
            )
        else:
            self.C3_p3 = CSPLayer(
                int(2 * in_channels[0] * width),
                int(in_channels[0] * width),
                round(3 * depth),
                False,
                expansion=1 if depthwise or fix_expand else expand_ratio,
                depthwise=depthwise,
                act=act,
            )

        # bottom-up conv
        self.bu_conv2 = Conv(int(in_channels[0] * width),
                              int(in_channels[0] * width),
                              3,
                              2,
                              act=act)
        if self.use_neck_attention:
            self.C3_n3 = CSPLayerWithAttention(
                int(2 * in_channels[0] * width),
                int(in_channels[1] * width),
                round(3 * depth),
                False,
                expansion=expand_ratio,
                depthwise=depthwise,
                act=act,
                attention_type=self.attention_type
            )
        else:
            self.C3_n3 = CSPLayer(
                int(2 * in_channels[0] * width),
                int(in_channels[1] * width),
                round(3 * depth),
                False,
                expansion=expand_ratio,
                depthwise=depthwise,
                act=act,
            )

        # bottom-up conv
        self.bu_conv1 = Conv(int(in_channels[1] * width),
                              int(in_channels[1] * width),
                              3,
                              2,
                              act=act)
        if self.use_neck_attention:
            self.C3_n4 = CSPLayerWithAttention(
                int(2 * in_channels[1] * width),
                int(in_channels[2] * width),
                round(3 * depth),
                False,
                expansion=expand_ratio,
                depthwise=depthwise,
                act=act,
                attention_type=self.attention_type
            )
        else:
            self.C3_n4 = CSPLayer(
                int(2 * in_channels[1] * width),
                int(in_channels[2] * width),
                round(3 * depth),
                False,
                expansion=expand_ratio,
                depthwise=depthwise,
                act=act,
            )

    def forward(self, input):
        """
        Args:
            inputs: input images.

        Returns:
            Tuple[Tensor]: FPN feature.
        """
        if self.is_deploy:
            input = input / 255.

        #  backbone
        out_features = self.backbone(input)
        features = [out_features[f] for f in self.in_features]
        [x2, x1, x0] = features
        
        # 对backbone输出应用注意力机制
        if self.use_backbone_attention:
            if self.attention_type == 'cbam':
                # 应用已初始化的注意力模块
                x2 = self.cbam_x2(x2)
                x1 = self.cbam_x1(x1)
                x0 = self.cbam_x0(x0)
            elif self.attention_type == 'ema':
                # 应用已初始化的EMA注意力模块
                x2 = self.ema_x2(x2)
                x1 = self.ema_x1(x1)
                x0 = self.ema_x0(x0)

        fpn_out0 = self.lateral_conv0(x0)  # 1024->512/32
        f_out0 = self.upsample(fpn_out0)  # 512/16
        f_out0 = torch.cat([f_out0, x1], 1)  # 512->1024/16
        f_out0 = self.C3_p4(f_out0)  # 1024->512/16

        fpn_out1 = self.reduce_conv1(f_out0)  # 512->256/16
        f_out1 = self.upsample(fpn_out1)  # 256/8
        f_out1 = torch.cat([f_out1, x2], 1)  # 256->512/8
        pan_out2 = self.C3_p3(f_out1)  # 512->256/8

        p_out1 = self.bu_conv2(pan_out2)  # 256->256/16
        p_out1 = torch.cat([p_out1, fpn_out1], 1)  # 256->512/16
        pan_out1 = self.C3_n3(p_out1)  # 512->512/16

        p_out0 = self.bu_conv1(pan_out1)  # 512->512/32
        p_out0 = torch.cat([p_out0, fpn_out0], 1)  # 512->1024/32
        pan_out0 = self.C3_n4(p_out0)  # 1024->1024/32

        outputs = pan_out0
        return outputs


class YOLOXHead(nn.Module):
    def __init__(
        self,
        params,
        num_classes,
        head_width=1.0,
        yolo_width=1.0,
        in_channels=[256, 512, 1024],
        act="silu",
        depthwise=False,
        use_cam=False,
        attention_type='ema',  # 将默认注意力类型改为'ema'
        use_head_attention=False,      # 独立控制head注意力机制
        use_cls_attention=False,       # 独立控制分类分支注意力机制
        use_reg_attention=False,       # 独立控制回归分支注意力机制
    ):
        """
        Args:
            act (str): activation type of conv. Defalut value: "silu".
            depthwise (bool): whether apply depthwise conv in conv branch. Defalut value: False.
            use_head_attention (bool): whether to use attention in head, global control switch
            use_cls_attention (bool): whether to use attention in classification branch
            use_reg_attention (bool): whether to use attention in regression branch
        """
        super().__init__()
        self.params = params
        self.n_anchors = 1
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.use_cam = use_cam
        self.attention_type = attention_type
        # 强制使用传入的参数值，不进行额外的getattr获取
        self.use_head_attention = use_head_attention
        self.use_cls_attention = use_cls_attention
        self.use_reg_attention = use_reg_attention
        Conv = DWConv if depthwise else BaseConv
        
        # 添加CBAM注意力模块到分类和回归分支
        self.cls_attention = None
        self.reg_attention = None
        # 如果use_head_attention为True，或者use_cls_attention为True，则添加分类分支注意力
        if (self.use_head_attention or self.use_cls_attention):
            if self.attention_type == 'cbam':
                self.cls_attention = CBAMAttention(int(256 * head_width))
            elif self.attention_type == 'ema':
                self.cls_attention = EMAAttention(int(256 * head_width))
            elif self.attention_type == 'eca':
                self.cls_attention = ECAAttention(int(256 * head_width))
        # 如果use_head_attention为True，或者use_reg_attention为True，则添加回归分支注意力
        if (self.use_head_attention or self.use_reg_attention):
            if self.attention_type == 'cbam':
                self.reg_attention = CBAMAttention(int(256 * head_width))
            elif self.attention_type == 'ema':
                self.reg_attention = EMAAttention(int(256 * head_width))
            elif self.attention_type == 'eca':
                self.reg_attention = ECAAttention(int(256 * head_width))

        self.cls_convs = nn.Sequential(*[
            Conv(
                in_channels=int(256 * head_width),
                out_channels=int(256 * head_width),
                ksize=3,
                stride=1,
                act=act,
            ),
            Conv(
                in_channels=int(256 * head_width),
                out_channels=int(256 * head_width),
                ksize=3,
                stride=1,
                act=act,
            ),
        ])
        self.reg_convs = nn.Sequential(*[
            Conv(
                in_channels=int(256 * head_width),
                out_channels=int(256 * head_width),
                ksize=3,
                stride=1,
                act=act,
            ),
            Conv(
                in_channels=int(256 * head_width),
                out_channels=int(256 * head_width),
                ksize=3,
                stride=1,
                act=act,
            ),
        ])
        self.entryline_preds = nn.Conv2d(
            in_channels=int(256 * head_width),
            out_channels=2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.sepline_preds = nn.Conv2d(
            in_channels=int(256 * head_width),
            out_channels=2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.reg_preds = nn.Conv2d(
            in_channels=int(256 * head_width),
            out_channels=2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.obj_preds = nn.Conv2d(
            in_channels=int(256 * head_width),
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.occ_preds = nn.Conv2d(
            in_channels=int(256 * head_width),
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.stems = BaseConv(
            in_channels=int(self.in_channels[-1] * yolo_width),
            out_channels=int(256 * head_width),
            ksize=1,
            stride=1,
            act=act,
        )

    def initialize_biases(self, prior_prob):

        b = self.reg_preds.bias.view(self.n_anchors, -1)
        b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
        self.reg_preds.bias = torch.nn.Parameter(b.view(-1),
                                                 requires_grad=True)

        b = self.entryline_preds.bias.view(self.n_anchors, -1)
        b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
        self.entryline_preds.bias = torch.nn.Parameter(b.view(-1),
                                                 requires_grad=True)

        b = self.sepline_preds.bias.view(self.n_anchors, -1)
        b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
        self.sepline_preds.bias = torch.nn.Parameter(b.view(-1),
                                                 requires_grad=True)

        b = self.obj_preds.bias.view(self.n_anchors, -1)
        b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
        self.obj_preds.bias = torch.nn.Parameter(b.view(-1),
                                                 requires_grad=True)

        b = self.occ_preds.bias.view(self.n_anchors, -1)
        b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
        self.occ_preds.bias = torch.nn.Parameter(b.view(-1),
                                                 requires_grad=True)

    def forward(self, x):

        x = self.stems(x)
        cls_x = x
        reg_x = x

        cls_feat = self.cls_convs(cls_x)
        # 应用分类注意力
        if self.use_head_attention or self.use_cls_attention:
            # 确保分类注意力模块存在
            if not hasattr(self, 'cls_attention') or self.cls_attention is None:
                print(f"Warning: cls_attention not found, creating it with channels={cls_feat.shape[1]}")
                if self.attention_type == 'cbam':
                    # 确保在当前设备上创建注意力模块（自动匹配特征图所在设备）
                    self.cls_attention = CBAMAttention(cls_feat.shape[1]).to(cls_feat.device)
                elif self.attention_type == 'ema':
                    self.cls_attention = EMAAttention(cls_feat.shape[1]).to(cls_feat.device)
                elif self.attention_type == 'eca':
                    self.cls_attention = ECAAttention(cls_feat.shape[1]).to(cls_feat.device)
            
            if hasattr(self, 'cls_attention') and self.cls_attention is not None:
                cls_feat = self.cls_attention(cls_feat)
        entryline_output = self.entryline_preds(cls_feat)  # 2 channel
        sepline_output = self.sepline_preds(cls_feat)  # 2 channel

        reg_feat = self.reg_convs(reg_x)
        # 应用回归注意力
        if self.use_head_attention or self.use_reg_attention:
            # 确保回归注意力模块存在
            if not hasattr(self, 'reg_attention') or self.reg_attention is None:
                print(f"Warning: reg_attention not found, creating it with channels={reg_feat.shape[1]}")
                if self.attention_type == 'cbam':
                    # 确保在当前设备上创建注意力模块（自动匹配特征图所在设备）
                    self.reg_attention = CBAMAttention(reg_feat.shape[1]).to(reg_feat.device)
                elif self.attention_type == 'ema':
                    self.reg_attention = EMAAttention(reg_feat.shape[1]).to(reg_feat.device)
                elif self.attention_type == 'eca':
                    self.reg_attention = ECAAttention(reg_feat.shape[1]).to(reg_feat.device)
            
            if hasattr(self, 'reg_attention') and self.reg_attention is not None:
                reg_feat = self.reg_attention(reg_feat)
        position_output = self.reg_preds(reg_feat)  # 2 channel
        confidence_output = self.obj_preds(reg_feat)# 1 channel
        occupied_output = self.occ_preds(reg_feat)  # 1 channel

        if self.params.without_exp:
            output = torch.cat([
                confidence_output,  # (0, 1)  confidence
                position_output,    # (0, 1)  offset x, y
                sepline_output,     # (-1, 1) sepline_x和y
                entryline_output,   # (-1, 1) entryline_x和y
                occupied_output,    # (0, 1)  occupied
            ], 1)
        else:
            output = torch.cat([
                confidence_output.sigmoid(),# (0, 1)  confidence
                position_output.sigmoid(),  # (0, 1)  offset x, y
                sepline_output.tanh(),      # (-1, 1) sepline_x和y
                entryline_output.tanh(),    # (-1, 1) entryline_x和y
                occupied_output.sigmoid(),  # (0, 1)  occupied
            ], 1)

        if self.params.is_BNC:
            b, c, h, w = output.shape
            output = output.reshape(b, c, -1).permute(0, 2, 1)
        return output


def get_model(params):
    """
    创建YOLOX模型实例，并配置各组件的注意力机制
    
    注意力机制配置参数说明：
    
    全局开关：
    - params.use_cam: 是否启用注意力机制，设置为True后可通过组件级开关控制具体应用位置
    - params.attention_type: 注意力机制类型，目前支持'cbam'和'ema'
    
    组件级开关：
    - params.use_backbone_attention: 是否在backbone部分使用注意力机制
    - params.use_neck_attention: 是否在neck部分使用注意力机制（将替换CSPLayer为CSPLayerWithAttention）
    - params.use_head_attention: 是否在head部分全局启用注意力机制
    
    Head内部分支开关（当use_head_attention=False时，可以单独控制）：
    - params.use_cls_attention: 是否在分类分支使用注意力机制
    - params.use_reg_attention: 是否在回归分支使用注意力机制
    
    配置示例：
    # 仅在分类分支使用注意力
    params.use_cam = True
    params.use_cls_attention = True
    
    # 在backbone和分类分支同时使用注意力
    params.use_cam = True
    params.use_backbone_attention = True
    params.use_cls_attention = True
    
    # 在所有组件使用注意力
    params.use_cam = True
    params.use_backbone_attention = True
    params.use_neck_attention = True
    params.use_head_attention = True
    """
    def init_yolo(M):
        for m in M.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-3
                m.momentum = 0.03

    # 从params中获取注意力机制配置参数，如果没有则使用默认值
    # 注意：如果use_cam=True但没有设置组件级开关，组件级开关默认为False
    params.use_cam = getattr(params, 'use_cam', False)
    params.attention_type = getattr(params, 'attention_type', 'ema')  # 将默认注意力类型改为'ema'
    # 组件级注意力开关，可独立控制
    params.use_backbone_attention = getattr(params, 'use_backbone_attention', False)
    params.use_neck_attention = getattr(params, 'use_neck_attention', False)
    params.use_head_attention = getattr(params, 'use_head_attention', False)
    params.use_cls_attention = getattr(params, 'use_cls_attention', False)
    params.use_reg_attention = getattr(params, 'use_reg_attention', False)
    
    # 以下是硬编码配置示例，仅供参考
    # 实际使用时，应该在调用get_model之前，通过传入的params对象配置注意力参数
    # 这样可以根据不同的实验需求灵活调整注意力的使用位置
    # 例如：
    # 在train.py或其他调用get_model的地方：
    # params.use_cam = True                # 启用注意力机制
    # params.use_cls_attention = True      # 在分类分支使用注意力
    # params.use_backbone_attention = True # 在backbone使用注意力
    # 
    # 如果需要使用默认配置，可以直接调用get_model(params)
    # 默认情况下，所有注意力开关都是False，需要显式启用
    # params.use_cam = getattr(params, 'use_cam', False)
    # params.attention_type = getattr(params, 'attention_type', 'ema')  # 默认使用ema注意力
    
    # 为了演示如何启用注意力，这里可以取消注释下面的配置
    # params.use_cam = True
    # params.use_backbone_attention = False
    # params.use_neck_attention = False
    # params.use_head_attention = True
    # params.use_cls_attention = True
    # params.use_reg_attention = True
    
    # 确保在初始化时正确传递注意力相关参数
    backbone = YOLOPAFPN(params,
                         params.in_dim,
                         params.yolo_depth,
                         params.yolo_width,
                         in_channels=params.in_channels,
                         act=params.yolo_act,
                         depthwise=params.dwconv,
                         expand_ratio=params.expand_ratio,
                         use_cam=params.use_cam,
                         attention_type=params.attention_type,  # 使用params中配置的注意力类型
                         use_backbone_attention=params.use_backbone_attention,
                         use_neck_attention=params.use_neck_attention)
    head = YOLOXHead(params,
                     params.yolox_params['num_classes'],
                     in_channels=params.in_channels,
                     head_width=params.head_width,
                     yolo_width=params.yolo_width,
                     act=params.yolo_act,
                     depthwise=params.dwconv,
                     use_cam=params.use_cam,
                     attention_type=getattr(params, 'head_attention_type', params.attention_type),  # 使用head专用注意力类型，如果没有则使用默认类型
                     use_head_attention=params.use_head_attention,
                     use_cls_attention=params.use_cls_attention,
                     use_reg_attention=params.use_reg_attention)
    model = YOLOX(backbone, head)

    model.apply(init_yolo)
    model.head.initialize_biases(1e-2)
    return model