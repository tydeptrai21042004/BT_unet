"""Numerical smoke test on an existing author source tree. No Git/network or datasets.

Run from BT_unet repository root:
python -m scripts.revision.smoke_afdseg_source --source /path/to/AFDSeg --device cuda:0 --batch 3
This is diagnostic only and never writes experimental metrics or completion receipts.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from src.models.official import afdseg


def fingerprint(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*.py')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch', type=int, default=1, choices=(1,2,3,6))
    parser.add_argument('--output', type=Path)
    a=parser.parse_args()
    root=a.source.resolve()
    if not (root/'nets/FHNet/TSFormer.py').is_file():
        raise FileNotFoundError('Pass extracted author archive root containing nets/')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Enable CUDA or specify --device cpu')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    sys.path.insert(0,str(root))
    before=fingerprint(root)
    # Diagnostic path: bypass only Git metadata validation for local ZIPs.
    # The production adapter still verifies the pinned checkout and hashes.
    with patch.object(afdseg, 'source', return_value=root):
        model=afdseg.AFDSeg(source_dir=str(root),source_commit='local-smoke-only').to(device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    x=torch.randn(a.batch,3,352,352,device=device)
    y=(torch.rand(a.batch,1,352,352,device=device)>0.5).float()
    optim=torch.optim.AdamW(model.parameters(),lr=3e-4)
    optim.zero_grad(set_to_none=True)
    outs=model(x)
    assert outs['main'].shape==y.shape and outs['aux'][0].shape==y.shape
    loss=F.binary_cross_entropy_with_logits(outs['main'],y)+F.binary_cross_entropy_with_logits(outs['aux'][0],y)
    assert torch.isfinite(loss)
    loss.backward()
    for branch in (model.net.segmodel,model.net.transmodel):
        assert any(p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().max().item()>0
                   for p in branch.parameters()), 'Missing branch gradients'
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
    optim.step()
    del outs, loss, y, optim
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        fast=model(x[:1])
        original=afdseg.binary(model.net(x[:1])[0],x[:1])
        torch.testing.assert_close(fast,original)
        del original,fast
        eval_input=x[:1].expand(4,-1,-1,-1).contiguous()
        pred=model(eval_input)
        assert tuple(pred.shape)==(4,1,352,352) and torch.isfinite(pred).all()
    model.load_state_dict(model.state_dict(),strict=True)
    assert before==fingerprint(root),'Author source changed'
    report=dict(status='numerical_smoke_pass_NOT_EXPERIMENT_RESULTS',
                implementation_variant=model.implementation_variant,
                source='local archive; git identity not verified by this smoke',
                device=str(device),batch=a.batch,
                parameters=sum(p.numel() for p in model.parameters()),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                training_forward=True,backward_both_branches=True,optimizer_step=True,
                evaluation_batch4=True,eval_matches_original_cseg=True,strict_state_reload=True)
    print(json.dumps(report,indent=2))
    if a.output:
        a.output.write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
