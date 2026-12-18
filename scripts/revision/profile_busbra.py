"""Real one-minibatch forward/backward/optimizer sanity check for any roster model."""
import argparse,json
from pathlib import Path
import torch,yaml
from src.models import build_model
from src.engine.output_utils import compute_supervised_loss,parse_model_output
from scripts.train_one import build_dataloaders,build_optimizer,build_loss
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text());t=cfg['train'];torch.manual_seed(t['seed'])
    torch.cuda.reset_peak_memory_stats()
    model=build_model(cfg['model']['name'],cfg['model']).cuda().train()
    opt=build_optimizer(model,cfg);loader,_=build_dataloaders(cfg);batch=next(iter(loader));x,y=batch['image'].cuda(),batch['mask'].cuda()
    loss,_,parsed=compute_supervised_loss(model(x),y,main_loss_fn=build_loss(t['loss']),
        use_aux_outputs=t.get('use_aux_outputs_loss',False),aux_weights=t.get('aux_output_weights'))
    assert parsed.main.shape==y.shape and torch.isfinite(loss)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
    del loss,parsed,opt
    model.eval()
    with torch.inference_mode():
        z=parse_model_output(model(x[:1].expand(4,-1,-1,-1).contiguous())).main
        assert z.shape==(4,1,*x.shape[-2:]) and torch.isfinite(z).all()
    report={'status':'real_gpu_minibatch_ok','model':cfg['model']['name'],'physical_batch':cfg['data']['batch_size'],
            'effective_batch':cfg['data']['batch_size']*t['gradient_accumulation_steps'],
            'parameters':sum(p.numel() for p in model.parameters()),'peak_allocated_mib':torch.cuda.max_memory_allocated()/1048576}
    Path(a.output).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
