from pathlib import Path
import ast, hashlib, importlib, importlib.util, sys, inspect, types
from torch import nn
from src.models.registry import register_model
from .source417 import source, binary, resolve_source_config

# Exact normalized text hashes from the supplied incomplete author archive.
_SEG_SHA = '9148830a57cb3ff18489e6791207d68ff80d744895d99fbe79f82948f015aeee'
_NETWORK_SHA = '5994f09961e6f3258e765e27d01b2be746985a6c5f3eb623c2443140e617c9c9'
RECONSTRUCTED_VARIANT = 'AFD-Seg reconstructed public-source variant (not faithful published reproduction)'


def _sha_text(path):
    return hashlib.sha256(Path(path).read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def _resnet50_stages(pretrained=None):
    """Reconstruct the missing author factory's observable five-stage contract.

    Standard torchvision ResNet-50, no classifier, no implicit weights download.
    _Seg registers the returned stages individually as layer1 ... layer5.
    """
    from torchvision.models import resnet50
    if pretrained is not None and pretrained is not False:
        raise ValueError('Reconstructed AFD-Seg uses random initialization only')
    net = resnet50(weights=None)
    return [nn.Sequential(net.conv1, net.bn1, net.relu),
            nn.Sequential(net.maxpool, net.layer1),
            net.layer2, net.layer3, net.layer4]


def _legacy_cba(donor):
    """Translate the missing CNN CBA interface to the available author's CBA."""
    def cba(*, k, c, outc, p):
        if p != k // 2:
            raise ValueError('Unexpected AFD-Seg CBA padding')
        return donor(in_planes=c, out_planes=outc, kernel=k, stride=1)
    return cba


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
    repaired = set()
    while True:
        try:
            return checked('nets.FHNet.TSFormer')
        except ModuleNotFoundError as exc:
            if exc.name in repaired:
                raise
            repaired.add(exc.name)
            if exc.name == 'nets.Transim.sample':
                transim_network()
            elif exc.name == 'nets.backbone':
                # There is no original resnet50 in the supplied author's tree.
                # Enforce exact known calling code before reconstructing the ABI.
                if (_sha_text(root / 'nets/FHNet/_seg.py') != _SEG_SHA
                        or _sha_text(root / 'nets/Transim/network.py') != _NETWORK_SHA):
                    raise ImportError('Unknown AFD-Seg source; refusing unverified backbone reconstruction') from exc
                if 'nets.backbone' in sys.modules or hasattr(nets, 'backbone'):
                    raise RuntimeError('Upstream module collision: nets.backbone')
                donor = transim_network()
                alias = types.ModuleType('nets.backbone')
                alias.__file__ = donor.__file__
                alias.__package__ = 'nets'
                alias.resnet50 = _resnet50_stages
                alias.CBA = _legacy_cba(donor.CBA)
                alias.reconstructed_variant = RECONSTRUCTED_VARIANT
                sys.modules['nets.backbone'] = alias
                nets.backbone = alias
                print('[AFDSEG RECONSTRUCTION]', RECONSTRUCTED_VARIANT, flush=True)
            else:
                raise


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
        self.implementation_variant = getattr(sys.modules.get('nets.backbone'),
                                              'reconstructed_variant',
                                              'AFD-Seg controlled public-source variant')
        # Upstream TSFormer sets decoder base to 7 (224/32) unconditionally.
        # Adapt only parameter-free reshape grids, preserving all learned weights.
        for i,side in ((3,11),(2,22),(1,44),(0,88)):
            layer=getattr(self.net.transmodel,f'decoder_{i}').layer_up
            if tuple(layer.input_resolution) not in [(side,side),(side*7//11,side*7//11)]: raise ValueError('Unexpected upstream decoder grid')
            layer.input_resolution=(side,side)
    def forward(self,x):
        # Inference in the author code uses only cseg. The two branches are
        # independent; skip the unused transformer at eval to reduce memory.
        if not self.training:
            c, *_ = self.net.segmodel(x)
            return binary(c, x)
        c,t,cf,tf=self.net(x)
        main=binary(c,x); aux=binary(t,x)
        # Official evaluation uses cseg. Both branches receive segmentation supervision.
        # No claim to reproduce author feature-distillation loss.
        return {'main':main,'aux':[aux]}
