import csv,json,math,pytest,torch
from collections import Counter
from scripts.kaggle.extension417 import plan,select,ROOT,read,METRICS
from src.models.official.source417 import binary
from src.models.registry import MODEL_REGISTRY
from src.models.proposal.bt_unet3d import Hermitian3D
from scripts.revision.run_volumetric import build_3d,predict_volume
from scripts.kaggle.pending417 import export,config

def test_manifest():
 rows=plan();assert len(rows)==411
 assert Counter(r['model'] for r in rows[363:])=={'afdseg':21,'transunet':21,'unet3d':3,'bt_unet3d':3}
 assert sum(int(r['epochs']) for r in rows[363:])==2880
 assert len(select('382-384,403-405'))==6
 assert len(select('364-405,412-417'))==48
 assert [int(r['experiment_number']) for r in select('412-417')]==list(range(412,418))
 assert all(r['dataset']=='msd_prostate' for r in select('412-417'))
 for x in ('1-363','363-364','418','400-399','406','406-411','405-412','364-417'):
  with pytest.raises(ValueError):select(x)

def test_frozen():
 rows=read(ROOT/'configs/auto417/historical363.csv');assert len(rows)==363
 assert sum(bool(r[k]) for r in rows for k in METRICS)==4284
 assert all(r['id']==r2['experiment_id'] for r,r2 in zip(plan()[:363],rows))

def test_binary_probability():
 z=torch.randn(2,2,5,7);x=torch.zeros(2,3,5,7)
 torch.testing.assert_close(binary(z,x).sigmoid(),z.softmax(1)[:,1:2])

def test_hermitian():
 model=Hermitian3D(4)
 for shape in [(5,6,7),(6,5,8)]:
  a,p=model.response(shape);d,h,w=shape
  for j in ([0,w//2] if w%2==0 else [0]):
   negd=(-torch.arange(d))%d;negh=(-torch.arange(h))%h
   torch.testing.assert_close(a[...,j],a[...,j].index_select(-2,negd).index_select(-1,negh));torch.testing.assert_close(p[...,j],-p[...,j].index_select(-2,negd).index_select(-1,negh))
  x=torch.randn(1,4,*shape,requires_grad=True);out=model(x);assert out.shape==x.shape;out.square().mean().backward();assert torch.isfinite(x.grad).all()

def test_multimodal_model():
 for n in ('unet3d','bt_unet3d'):
  for c in (1,2):
   model=build_3d(n,channels=(4,8),in_channels=c,hermitian=True);x=torch.randn(1,c,8,8,8);y=model(x);assert y.shape==(1,1,8,8,8);y.mean().backward()
   result=predict_volume(model.eval(),x,(8,8,8))[0,0];assert result.shape==(8,8,8)

def test_config(tmp_path):
 for r in (plan()[363],plan()[384]):
  c=config(r,tmp_path,tmp_path/'out',tmp_path/'official','a'*40,2);assert c['train']['epochs']==100;assert c['train']['gradient_accumulation_steps']==3;assert c['data']['batch_size']==2;assert c['train']['use_aux_outputs_loss']==(r['model']=='afdseg')

def test_empty_export(tmp_path):
 assert len(export(tmp_path))==48;assert json.loads((tmp_path/'status.json').read_text())['new_completed']==0


def test_registry():
 assert 'afdseg' in MODEL_REGISTRY and 'transunet' in MODEL_REGISTRY
 assert MODEL_REGISTRY['afdseg'].__module__=='src.models.official.afdseg'
 assert MODEL_REGISTRY['transunet'].__module__=='src.models.official.transunet'


def test_mri_only_acquisition():
 from scripts.kaggle.acquire_msd import TASKS
 assert TASKS=={'msd_prostate':('Task05_Prostate',32,22,5,2)}
