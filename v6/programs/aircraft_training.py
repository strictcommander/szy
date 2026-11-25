"""四点定位损失：定位容差不应由关键点数量的倒数决定。"""
import runtime
from copy import copy
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.nn.tasks import PoseModel
from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.models.yolo.pose.val import PoseValidator

LANDMARK_SIGMA=.025


class VisiblePointRegression(torch.nn.Module):
    """按物体尺度归一化的SmoothL1；远离标签时仍保留有效梯度。"""
    def forward(self,pred_kpts,gt_kpts,kpt_mask,area):
        normalized=(pred_kpts[...,:2]-gt_kpts[...,:2])/area.sqrt().clamp_min(1e-6).unsqueeze(-1)
        error=F.smooth_l1_loss(normalized,torch.zeros_like(normalized),beta=.02,reduction='none').sum(-1)
        visible=kpt_mask.sum(dim=1)
        return ((error*kpt_mask).sum(dim=1)/visible.clamp_min(1)).mean()


class AircraftPoseModel(PoseModel):
    def init_criterion(self):
        loss=super().init_criterion()
        if self.kpt_shape!=[4,3]:raise ValueError('本训练器只接受飞机四点')
        loss.keypoint_loss=VisiblePointRegression()
        return loss


class AircraftValidator(PoseValidator):
    def init_metrics(self,model):
        super().init_metrics(model)
        self.sigma=np.full(4,LANDMARK_SIGMA)


class AircraftTrainer(PoseTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=AircraftPoseModel(cfg,nc=self.data['nc'],ch=self.data['channels'],data_kpt_shape=self.data['kpt_shape'],verbose=verbose)
        if weights:model.load(weights)
        return model
    def get_validator(self):
        self.loss_names='box_loss','pose_loss','kobj_loss','cls_loss','dfl_loss'
        return AircraftValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)
