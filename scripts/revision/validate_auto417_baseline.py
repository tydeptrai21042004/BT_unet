"""Real training minibatch profile; never emits experimental results."""
import argparse,json
from pathlib import Path
import torch,yaml
from src.models import build_model
from scripts.train_one import build_dataloaders,build_loss,build_optimizer
from src.engine.output_utils import compute_supervised_loss

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args();cfg=yaml.safe_load(Path(a.config).read_text());torch.manual_seed(cfg['train']['seed']);device='cuda:0';m=build_model(cfg['model']['name'],cfg['model']).to(device).train();optimizer=build_optimizer(m,cfg);loader,_=build_dataloaders(cfg);b=next(iter(loader));x,y=b['image'].to(device),b['mask'].to(device);torch.cuda.reset_peak_memory_stats();loss,_,parsed=compute_supervised_loss(m(x),y,main_loss_fn=build_loss('bce_dice'),use_aux_outputs=cfg['train']['use_aux_outputs_loss'],aux_weights=cfg['train'].get('aux_output_weights'))
 if parsed.main.shape!=y.shape or not torch.isfinite(loss):raise ValueError('Bad model output/loss')
 loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);optimizer.step();m.eval()
 with torch.no_grad():
  out=m(x[:1]);assert out.shape==y[:1].shape and torch.isfinite(out).all()
  # Validate the same four-sample inference batch used by historical evaluation.
  del out
  eval_input=x[:1].expand(4,-1,-1,-1).contiguous();out=m(eval_input)
  assert out.shape==(4,1,*x.shape[-2:]) and torch.isfinite(out).all()
 # Actual full checkpoint roundtrip on CPU tensors, no dummy result export.
 state={k:v.detach().cpu() for k,v in m.state_dict().items()};m.load_state_dict(state,strict=True)
 report={'implementation_variant':getattr(m,'implementation_variant','controlled public-source variant'),'status':'real_minibatch_forward_backward_optimizer_pass','model':cfg['model']['name'],'upstream_commit':cfg['model']['source_commit'],'parameters':sum(p.numel() for p in m.parameters()),'batch':len(x),'effective_batch':cfg['data']['batch_size']*cfg['train']['gradient_accumulation_steps'],'peak_memory_bytes':torch.cuda.max_memory_allocated(),'native_training_fidelity':'not established; controlled training','gradient_parameters':sum(p.numel() for p in m.parameters() if p.grad is not None)};Path(a.output).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
