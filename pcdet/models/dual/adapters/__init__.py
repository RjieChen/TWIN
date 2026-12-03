from .checkpoint_adapter import checkpoint_has_prefix_params, load_once_checkpoint_into_teacher_modules

__all__ = {
    'checkpoint_has_prefix_params': checkpoint_has_prefix_params,
    'load_once_checkpoint_into_teacher_modules': load_once_checkpoint_into_teacher_modules,
}
