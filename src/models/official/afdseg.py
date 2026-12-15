from pathlib import Path
import ast, importlib, importlib.util, sys, inspect, types
from torch import nn
from src.models.registry import register_model
from .source417 import source, binary, resolve_source_config

def _import_afdseg(root):
    """Resolve known author-checkout imports without editing upstream files."""
    root = Path(root).resolve()

    def checked(name):
        module = importlib.import_module(name)
        origin = getattr(module, '__file__', None)
        locations = [origin] if origin else list(getattr(module, '__path__', ()))
        if not locations or not all(Path(p).resolve().is_relative_to(root) for p in locations):
            raise RuntimeError(f'Upstream module collision: {name}')
        return module

    def transim_network():
        name = 'nets.Transim.network'
        try:
            return checked(name)
        except ModuleNotFoundError as exc:
            if exc.name != 'nets.Transim.sample':
                raise
        # The pinned author source imports three unused symbols from an
        # absent file. Execute the original module with only that import
        # removed; do not provide fake sample functions or replace layers.
        parent = checked('nets.Transim')
        spec = importlib.util.find_spec(name)
        expected = root / 'nets' / 'Transim' / 'network.py'
        if spec is None or not spec.origin or Path(spec.origin).resolve() != expected.resolve():
            raise RuntimeError('Unexpected AFD-Seg network source')
        if name in sys.modules or hasattr(parent, 'network'):
            raise RuntimeError('Upstream module collision: ' + name)
        tree = ast.parse(expected.read_bytes(), filename=str(expected))
        matches = [node for node in tree.body if isinstance(node, ast.ImportFrom)
                   and node.level == 0 and node.module == 'nets.Transim.sample']
        names = {'CSDN_Tem', 'CSDN_Temd', 'Hist_adjust'}
        if (len(matches) != 1 or len(matches[0].names) != len(names)
                or {a.name for a in matches[0].names} != names
                or any(a.asname for a in matches[0].names)
                or any(isinstance(node, ast.Name) and node.id in names
                       for node in ast.walk(tree))):
            raise ImportError('Cannot safely omit AFD-Seg sample import: upstream source differs or uses its symbols')
        tree.body.remove(matches[0])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            exec(compile(tree, str(expected), 'exec'), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        parent.network = module
        print('[AFDSEG COMPAT] Removed unused nets.Transim.sample import in memory', flush=True)
        return checked(name)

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
    # The pinned public TSFormer imports a missing nets.BuildRT.CBA.
    # Reuse the author's own CBA, not a locally invented layer. Preserve a
    # genuine BuildRT module if a newer upstream revision provides one.
    try:
        buildrt = checked('nets.BuildRT')
    except ModuleNotFoundError as exc:
        if exc.name != 'nets.BuildRT':
            raise
        donor = transim_network()
        cba = donor.CBA
        if not inspect.isclass(cba) or not issubclass(cba, nn.Module):
            raise TypeError('Unexpected upstream CBA type')
        inspect.signature(cba).bind(in_planes=64, out_planes=256)
        if hasattr(nets, 'BuildRT'):
            raise RuntimeError('Upstream module collision: nets.BuildRT')
        # Only expose the missing symbol. Keep its original class identity.
        buildrt = types.ModuleType('nets.BuildRT')
        buildrt.__file__ = donor.__file__
        buildrt.__package__ = 'nets'
        buildrt.CBA = cba
        sys.modules['nets.BuildRT'] = buildrt
        nets.BuildRT = buildrt
        print('[AFDSEG COMPAT] nets.BuildRT.CBA -> nets.Transim.network.CBA', flush=True)
    if not hasattr(buildrt, 'CBA'):
        raise ImportError('Upstream nets.BuildRT does not provide CBA')
    try:
        return checked('nets.FHNet.TSFormer')
    except ModuleNotFoundError as exc:
        if exc.name != 'nets.Transim.sample':
            raise
        transim_network()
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
