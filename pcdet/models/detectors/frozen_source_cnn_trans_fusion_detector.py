"""The complete TWIN detector with only its pretrained CNN encoders frozen."""
from .cnn_trans_fusion_detector import CnnTransFusionDetector


class FrozenSourceCnnTransFusionDetector(CnnTransFusionDetector):
    """Keep source parameters AND source running statistics fixed.

    The inherited forward path is unchanged. In particular, no whole-branch
    detach/no_grad is introduced, so adapters and fusion projections can train.
    """

    FROZEN_SUFFIXES = ('backbone_3d', 'backbone_2d')

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg, num_class, dataset)
        policy = model_cfg.get('FROZEN_SOURCE_ENCODER', {})
        if tuple(policy.get('MODULES', [])) != self.FROZEN_SUFFIXES:
            raise ValueError('Freeze exactly CNN backbone_3d and backbone_2d')
        if policy.get('FREEZE_RUNNING_STATS') is not True:
            raise ValueError('Frozen source encoders require fixed running statistics')
        if not model_cfg.CNN_BRANCH.get('PRETRAINED_CKPT'):
            raise ValueError('Frozen source experiment requires a pretrained CNN')
        stats = self.cnn_branch.get('pretrained_load_stats', {})
        self.frozen_encoder_names = tuple('cnn_' + name for name in self.FROZEN_SUFFIXES)
        for suffix, name in zip(self.FROZEN_SUFFIXES, self.frozen_encoder_names):
            loaded = stats.get(suffix, {})
            if (not loaded.get('source') or loaded.get('applied') != loaded.get('local')
                    or loaded.get('missing') or loaded.get('unexpected')):
                raise RuntimeError('Refusing to freeze an incompletely loaded source encoder: ' + name)
            module = getattr(self, name)
            module.requires_grad_(False)
            module.eval()
            print('[FrozenSource] %s: %d parameters fixed; all submodules in eval mode' %
                  (name, sum(p.numel() for p in module.parameters())), flush=True)
        # No new modules/parameters/buffers: checkpoint keys match the joint model.
        frozen = set(self.frozen_encoder_names)
        for name, parameter in self.named_parameters():
            expected_trainable = name.split('.', 1)[0] not in frozen
            if parameter.requires_grad != expected_trainable:
                raise RuntimeError('Unexpected freeze boundary: ' + name)

    def train(self, mode=True):
        super().train(mode)
        for name in getattr(self, 'frozen_encoder_names', ()):
            getattr(self, name).eval()
        return self
