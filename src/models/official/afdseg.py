from pathlib import Path
import importlib, copy, os, json
from torch import nn
from src.models.registry import register_model
from .source417 import source, binary, resolve_source_config

@register_model('afdseg')
class AFDSeg(nn.Module):
    def __init__(self,source_dir=None,source_commit=None,image_size=352,in_channels=3,num_classes=1):
        super().__init__()
        locked=resolve_source_config('afdseg',{'source_dir':source_dir,'source_commit':source_commit})
        root=source('afdseg',locked['source_dir'],locked['source_commit'])
        if (in_channels,num_classes,image_size)!=(3,1,352): raise ValueError('AUTO417 AFD-Seg contract')
        mod=importlib.import_module('nets.FHNet.TSFormer')
        if not Path(mod.__file__).resolve().is_relative_to(root): raise RuntimeError('Upstream module collision')
        # Preserve both author branches; disable author-local pretrained path.
        self.net=mod.TLGFormer(num_classes=2,pretrained=None,img_size=352)
        # Upstream TSFormer sets decoder base to 7 (224/32) unconditionally.
        # Adapt only parameter-free reshape grids, preserving all learned weights.
        for i,side in ((3,11),(2,22),(1,44),(0,88)):
            layer=getattr(self.net.transmodel,f'decoder_{i}').layer_up
            if tuple(layer.input_resolution) not in [(side,side),(side*7//11,side*7//11)]: raise ValueError('Unexpected upstream decoder grid')
            layer.input_resolution=(side,side)
    def forward(self,x):
        c,t,cf,tf=self.net(x)
        main=binary(c,x); aux=binary(t,x)
        # Official evaluation uses cseg. Both branches receive segmentation supervision.
        # No claim to reproduce author feature-distillation loss.
        return {'main':main,'aux':[aux]} if self.training else main
