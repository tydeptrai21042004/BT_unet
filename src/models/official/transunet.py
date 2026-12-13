from pathlib import Path
import importlib, copy, os, json
from torch import nn
from src.models.registry import register_model
from .source417 import source, binary, resolve_source_config

@register_model('transunet')
class TransUNet(nn.Module):
    def __init__(self,source_dir=None,source_commit=None,image_size=352,in_channels=3,num_classes=1):
        super().__init__()
        locked=resolve_source_config('transunet',{'source_dir':source_dir,'source_commit':source_commit})
        root=source('transunet',locked['source_dir'],locked['source_commit'])
        if (in_channels,num_classes,image_size)!=(3,1,352): raise ValueError('AUTO417 TransUNet contract')
        mod=importlib.import_module('networks.vit_seg_modeling')
        if not Path(mod.__file__).resolve().is_relative_to(root): raise RuntimeError('Upstream module collision')
        cfg=copy.deepcopy(mod.CONFIGS['R50-ViT-B_16']); cfg.n_classes=1; cfg.n_skip=3; cfg.patches.grid=(22,22)
        self.net=mod.VisionTransformer(cfg,img_size=352,num_classes=1)
    def forward(self,x):
        z=self.net(x)
        if z.shape!=(x.shape[0],1,*x.shape[-2:]): raise ValueError('TransUNet output geometry mismatch')
        return z

