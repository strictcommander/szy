"""验证回归梯度、遮挡掩码和尺度归一化，不使用真实标注。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'programs'))
import runtime
import torch
from aircraft_training import VisiblePointRegression
loss=VisiblePointRegression()
pred=torch.full((2,4,3),100.,requires_grad=True);truth=torch.zeros_like(pred);mask=torch.ones((2,4),dtype=torch.bool);area=torch.full((2,1),10000.)
value=loss(pred,truth,mask,area);value.backward();assert torch.isfinite(pred.grad).all() and (pred.grad[...,:2]!=0).all()
pred2=pred.detach().clone().requires_grad_();mask[:,0]=False
loss(pred2,truth,mask,area).backward();assert (pred2.grad[:,0]==0).all()
assert torch.allclose(loss(pred,truth,mask,area),loss(pred*2,truth*2,mask,area*4))
print('passed=3 failed=0')
