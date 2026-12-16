"""Symbolic shape execution ONLY. Not PyTorch numerical execution."""
import argparse, ast, sys, types, math, numpy as np, importlib, inspect, hashlib
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, required=True)
root=parser.parse_args().source.resolve()
assert (root/'nets/FHNet/TSFormer.py').is_file(), 'Specify extracted upstream source root'
sys.path.insert(0,str(root)); sys.dont_write_bytecode=True
class T:
    def __init__(self,*s): self.shape=tuple(s)
    @property
    def ndim(self): return len(self.shape)
    def size(self):return self.shape
    def reshape(self,*s):
        if len(s)==1 and isinstance(s[0],(list,tuple)):s=tuple(s[0])
        if -1 in s:
            i=s.index(-1); n=math.prod(self.shape); d=math.prod(x for x in s if x!=-1)
            assert n%d==0,(self.shape,s)
            s=(*s[:i],n//d,*s[i+1:])
        assert math.prod(s)==math.prod(self.shape),(self.shape,s)
        return T(*s)
    view=reshape
    def permute(self,*p):
        if len(p)==1:p=tuple(p[0])
        return T(*(self.shape[i] for i in p))
    def transpose(self,a,b):
        p=list(range(self.ndim));p[a],p[b]=p[b],p[a];return self.permute(*p)
    def flatten(self,start=0,end=-1):
        end=end%self.ndim
        return T(*self.shape[:start],math.prod(self.shape[start:end+1]),*self.shape[end+1:])
    def __getitem__(self,k):return T(*np.broadcast_to(np.array(0),self.shape)[k].shape)
    def __add__(self,o):return T(*np.broadcast_shapes(self.shape,o.shape)) if isinstance(o,T) else self
    __mul__=__add__; __sub__=__add__
    def __matmul__(self,o):
        assert self.shape[-1]==o.shape[-2],(self.shape,o.shape)
        return T(*np.broadcast_shapes(self.shape[:-2],o.shape[:-2]),self.shape[-2],o.shape[-1])
    def clone(self):return self
    contiguous=clone
    def softmax(self,dim):return self
    def repeat(self,*s):return T(*(a*b for a,b in zip(self.shape,s)))
    def expand_as(self,o):assert np.broadcast_shapes(self.shape,o.shape)==o.shape;return o
class M:
    training=True
    def __init__(self,*a,**kw):pass
    def __call__(self,*a,**kw):return self.forward(*a,**kw)
    def forward(self,x):return x
    def modules(self):
        yield self
        for x in vars(self).values():
            if isinstance(x,M):yield from x.modules()
            elif isinstance(x,(tuple,list)):
                for e in x:
                    if isinstance(e,M):yield from e.modules()
    def eval(self):self.training=False;return self
class Seq(M):
    def __init__(self,*modules):self.items=modules
    def forward(self,x):
        for m in self.items:x=m(x)
        return x
class Linear(M):
    def __init__(self,a,b,*args,**kwargs):self.a=a;self.b=b;self.weight=None;self.bias=None
    def forward(self,x):
        assert x.shape[-1]==self.a,(x.shape,self.a,self.b)
        return T(*x.shape[:-1],self.b)
class Norm(M):
    def __init__(self,a,*args,**kw):self.a=a;self.weight=None;self.bias=None
    def forward(self,x):assert x.shape[-1]==self.a,(x.shape,self.a);return x
class Conv(M):
    def __init__(self,in_channels,out_channels,kernel_size,stride=1,padding=0,**kw):
        self.a=in_channels;self.b=out_channels;self.k=kernel_size;self.s=stride;self.p=padding;self.weight=None;self.bias=None
    def forward(self,x):
        b,c,h,w=x.shape; assert c==self.a,(x.shape,self.a,self.b)
        return T(b,self.b,(h+2*self.p-self.k)//self.s+1,(w+2*self.p-self.k)//self.s+1)
class BN(M):
    def __init__(self,a,*args,**kw):self.a=a
    def forward(self,x):assert x.shape[1]==self.a;return x
class Up(M):
    def __init__(self,scale_factor=2,**kw):self.s=scale_factor
    def forward(self,x):return T(*x.shape[:-2],*(int(a*self.s) for a in x.shape[-2:]))
def cat(xs,dim=0):
    ss=[x.shape for x in xs];dim=dim%len(ss[0]);s=list(ss[0])
    assert all(a[:dim]+a[dim+1:]==ss[0][:dim]+ss[0][dim+1:] for a in ss),(ss,dim)
    s[dim]=sum(a[dim] for a in ss);return T(*s)
def rearrange(x,pattern,p1,p2,c):
    b,h,w,d=x.shape;assert d==p1*p2*c;return T(b,h*p1,w*p2,c)
def module(name,**d):
    m=types.ModuleType(name);m.__dict__.update(d);sys.modules[name]=m;return m
nn=module('torch.nn',Module=M,Sequential=Seq,ModuleList=list,Linear=Linear,LayerNorm=Norm,Conv2d=Conv,BatchNorm2d=BN,UpsamplingBilinear2d=Up,Upsample=Up,ReLU=M,GELU=M,Identity=M,Sigmoid=M,Dropout=M,Dropout2d=M,Softmax=M,init=types.SimpleNamespace(xavier_uniform_=lambda x:None,zeros_=lambda x:None,ones_=lambda x:None))
F=module('torch.nn.functional',avg_pool2d=lambda x,k:x,interpolate=lambda x,size,**kw:T(*x.shape[:-2],*size),softmax=lambda x,dim:x)
nn.functional=F
torch=module('torch',nn=nn,Tensor=T,cat=cat,mul=lambda a,b:a*b);torch.fft=module('torch.fft')
module('einops',rearrange=rearrange)
# Model the torchvision feature interface, not its actual numerical layers.
def resnet50(weights=None):
    assert weights is None
    return types.SimpleNamespace(conv1=Conv(3,64,7,2,3),bn1=BN(64),relu=M(),maxpool=Conv(64,64,3,2,1),layer1=Conv(64,256,1),layer2=Conv(256,512,1,2),layer3=Conv(512,1024,1,2),layer4=Conv(1024,2048,1,2))
tv=module('torchvision');tv.models=module('torchvision.models',resnet50=resnet50)
src=Path(__file__).resolve().parents[1]/'src/models/official/afdseg.py'
tree=ast.parse(src.read_text())
tree.body=[n for n in tree.body if not isinstance(n,ast.ImportFrom) or n.module in ('pathlib','torch')]
def binary(z,x):
    assert z.ndim==4 and z.shape[1]==2 and z.shape[-2:]==x.shape[-2:]
    return z[:,1:2]-z[:,:1]
ns=dict(register_model=lambda key:lambda cls:cls,source=lambda *a:root,resolve_source_config=lambda *a:dict(source_dir=str(root),source_commit='test'),binary=binary)
exec(compile(tree,str(src),'exec'),ns)
model=ns['AFDSeg']()
for b in (1,3,6):
    x=T(b,3,352,352)
    model.training=True
    y=model(x)
    assert y['main'].shape==(b,1,352,352) and y['aux'][0].shape==(b,1,352,352)
    print('PASS actual author dual-branch symbolic forward batch',b,y['main'].shape,y['aux'][0].shape)
model.eval()
y=model(T(4,3,352,352));assert y.shape==(4,1,352,352)
print('PASS CNN-only symbolic evaluation batch 4',y.shape)
