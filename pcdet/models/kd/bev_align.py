"""Alignment module that projects teacher / student BEV features into a common
embedding space for knowledge distillation.

The module performs three steps:
    1. 1x1 Conv projection on student BEV  -> (B, feature_dim, Hs, Ws)
    2. 1x1 Conv projection on teacher BEV  -> (B, feature_dim, Ht, Wt)
    3. Spatial alignment via interpolation so student / teacher features share
       the same BEV grid before the distillation loss is computed.

The teacher branch is always detached so no gradient flows back to the frozen
teacher backbone.  By default the teacher projection is frozen as well, keeping
the distillation target fixed while the student projection learns to align to it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVAlignModule(nn.Module):
    def __init__(
        self,
        student_channels,
        teacher_channels,
        feature_dim=256,
        align_target='student',
        use_norm=True,
        use_relu=False,
        interp_mode='bilinear',
        freeze_teacher_proj=True,
    ):
        """
        Args:
            student_channels: number of channels of student spatial_features_2d.
            teacher_channels: number of channels of teacher spatial_features_2d.
            feature_dim: shared embedding dimension for the KD loss.
            align_target: 'student' to resize teacher feature to student's BEV
                resolution, 'teacher' to resize student feature to teacher's
                resolution, 'fixed' to leave them unchanged (the loss must then
                handle different sizes).
            use_norm: append BatchNorm2d after the 1x1 projection.
            use_relu: append ReLU after the 1x1 projection.
            interp_mode: interpolation mode for spatial alignment.
            freeze_teacher_proj: keep the teacher-side projection fixed so the
                KD target cannot co-adapt with the student projection.
        """
        super().__init__()
        assert align_target in ('student', 'teacher', 'fixed'), align_target
        self.align_target = align_target
        self.interp_mode = interp_mode
        self.feature_dim = feature_dim
        self.freeze_teacher_proj = bool(freeze_teacher_proj)

        self.student_proj = self._build_proj(student_channels, feature_dim, use_norm, use_relu)
        self.teacher_proj = self._build_proj(teacher_channels, feature_dim, use_norm, use_relu)
        if self.freeze_teacher_proj:
            self._freeze_teacher_projection()

    @staticmethod
    def _build_proj(in_c, out_c, use_norm, use_relu):
        layers = [nn.Conv2d(in_c, out_c, kernel_size=1, bias=not use_norm)]
        if use_norm:
            layers.append(nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01))
        if use_relu:
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def _freeze_teacher_projection(self):
        for p in self.teacher_proj.parameters():
            p.requires_grad = False
        self.teacher_proj.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_teacher_proj:
            self.teacher_proj.eval()
        return self

    def forward(self, student_feat, teacher_feat):
        """
        Args:
            student_feat: (B, Cs, Hs, Ws) student BEV feature (gradient flows here).
            teacher_feat: (B, Ct, Ht, Wt) teacher BEV feature (frozen teacher).
        Returns:
            student_proj: (B, feature_dim, H, W)
            teacher_proj: (B, feature_dim, H, W).  When freeze_teacher_proj is
                True this is a fixed target; otherwise only teacher_feat is
                detached and gradients may update teacher_proj.
        """
        student_proj = self.student_proj(student_feat)

        teacher_feat = teacher_feat.detach()
        if self.freeze_teacher_proj:
            with torch.no_grad():
                teacher_proj = self.teacher_proj(teacher_feat)
        else:
            teacher_proj = self.teacher_proj(teacher_feat)

        # Spatial alignment
        align_corners = False if self.interp_mode != 'nearest' else None
        if self.align_target == 'student':
            target_size = student_proj.shape[-2:]
            if teacher_proj.shape[-2:] != target_size:
                teacher_proj = F.interpolate(
                    teacher_proj, size=target_size,
                    mode=self.interp_mode, align_corners=align_corners,
                )
        elif self.align_target == 'teacher':
            target_size = teacher_proj.shape[-2:]
            if student_proj.shape[-2:] != target_size:
                student_proj = F.interpolate(
                    student_proj, size=target_size,
                    mode=self.interp_mode, align_corners=align_corners,
                )

        return student_proj, teacher_proj
