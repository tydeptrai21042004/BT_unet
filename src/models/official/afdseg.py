from pathlib import Path
import importlib, sys
from torch import nn
from src.models.registry import register_model
from .source417 import source, binary, resolve_source_config

def _import_afdseg(root):
    """Resolve the author checkout's outdated SegFormer import without editing it."""
    root = Path(root).resolve()

    def checked(name):
        module = importlib.import_module(name)
        origin = getattr(module, '__file__', None)
        locations = [origin] if origin else list(getattr(module, '__path__', ()))
        if not locations or not all(Path(p).resolve().is_relative_to(root) for p in locations):
            raise RuntimeError(f'Upstream module collision: {name}')
        return module

    nets = checked('nets')
    try:
        checked('nets.TSFormer.segformer')
    except ModuleNotFoundError as exc:
        if exc.name not in ('nets.TSFormer', 'nets.TSFormer.segformer'):
            raise
        # The public checkout stores the original module under nets/FHNet.
        package = checked('nets.FHNet')
        segformer = checked('nets.FHNet.segformer')
        aliases = {'nets.TSFormer': package, 'nets.TSFormer.segformer': segformer}
        for name, module in aliases.items():
            if name in sys.modules and sys.modules[name] is not module:
                raise RuntimeError(f'Upstream module collision: {name}')
        if hasattr(nets, 'TSFormer') and nets.TSFormer is not package:
            raise RuntimeError('Upstream module collision: nets.TSFormer')
        sys.modules.update(aliases)
        nets.TSFormer = package
    return checked('nets.FHNet.TSFormer')


@register_model('afdseg')
class AFDSeg(nn.Module):
    def __init__(self,source_dir=None,source_commit=None,image_size=352,in_channels=3,num_classes=1):
        super().__init__()
        locked=resolve_source_config('afdseg',{'source_dir':source_dir,'source_commit':source_commit})
        root=source('afdseg',locked['source_dir'],locked['source_commit'])
        if (in_channels,num_classes,image_size)!=(3,1,352): raise ValueError('AUTO417 AFD-Seg contract')
        mod=_import_afdseg(root)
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
