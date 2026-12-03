import os

import torch
import tqdm
import time
import glob
from torch.nn.utils import clip_grad_norm_
from pcdet.utils import common_utils, commu_utils

# 整个进程内只打一次「首个非有限 loss」日志（多卡时各 rank 独立；主日志以 rank0 为准）
_FIRST_NONFINITE_LOSS_LOGGED = False
_FIRST_NONFINITE_GRAD_LOGGED = False
_DETECT_ANOMALY_ARMED = False


def _optim_flag(optim_cfg, key, default=False):
    if optim_cfg is None:
        return default
    if isinstance(optim_cfg, dict):
        return bool(optim_cfg.get(key, default))
    return bool(getattr(optim_cfg, key, default))


def _tb_dict_scalar_str(tb_dict, max_items=32):
    if not tb_dict:
        return '{}'
    parts = []
    for i, (k, v) in enumerate(tb_dict.items()):
        if i >= max_items:
            parts.append('...')
            break
        try:
            if hasattr(v, 'detach'):
                x = v.detach().float().cpu().reshape(-1)
                if x.numel() == 1:
                    parts.append(f'{k}={float(x):.6g}')
                else:
                    parts.append(f'{k}=<tensor shape={tuple(v.shape)}>')
            else:
                parts.append(f'{k}={v}')
        except Exception as ex:  # noqa: BLE001
            parts.append(f'{k}=<{ex}>')
    return '{' + ', '.join(parts) + '}'


def _log_fusion_stats(logger, tb_dict, accumulated_iter=None):
    if logger is None or not tb_dict or 'fusion_gate_mean' not in tb_dict:
        return

    def _to_float(key, default=0.0):
        val = tb_dict.get(key, default)
        try:
            if hasattr(val, 'detach'):
                val = val.detach().float().cpu().reshape(-1)[0]
            return float(val)
        except Exception:
            return float(default)

    iter_suffix = '' if accumulated_iter is None else f'  iter={int(accumulated_iter)}'
    logger.info(
        '    fusion gate_mean={:.4f} min={:.4f} max={:.4f}  '
        'inject={:.4f} raw_inject={:.4f} cap_mean={:.4f} cap_min={:.4f}  '
        'delta_norm={:.4g} delta_abs={:.4g}  '
        'aligned_norm={:.4g} aligned_abs={:.4g}  alpha={:.4g}{}'.format(
            _to_float('fusion_gate_mean'),
            _to_float('fusion_gate_min'),
            _to_float('fusion_gate_max'),
            _to_float('fusion_inject_ratio'),
            _to_float('fusion_raw_inject_ratio'),
            _to_float('fusion_cap_scale_mean', 1.0),
            _to_float('fusion_cap_scale_min', 1.0),
            _to_float('fusion_delta_norm'),
            _to_float('fusion_delta_mean_abs'),
            _to_float('fusion_aligned_norm'),
            _to_float('fusion_aligned_mean_abs'),
            _to_float('fusion_residual_scale'),
            iter_suffix,
        )
    )


def _log_bev_context_stats(logger, tb_dict, accumulated_iter=None):
    if logger is None or not tb_dict or 'bev_ctx_x_abs_mean' not in tb_dict:
        return

    def _to_float(key, default=0.0):
        val = tb_dict.get(key, default)
        try:
            if hasattr(val, 'detach'):
                val = val.detach().float().cpu().reshape(-1)[0]
            return float(val)
        except Exception:
            return float(default)

    iter_suffix = '' if accumulated_iter is None else f'  iter={int(accumulated_iter)}'
    is_film = _to_float('bev_ctx_is_film') > 0.5
    if is_film:
        logger.info(
            '    bev_ctx film scale={:.4f}  out/x={:.5g} delta/x={:.5g}  '
            'context/x={:.5g} add/x={:.5g} mul/x={:.5g}  '
            'x_abs={:.5g} out_abs={:.5g} delta_abs={:.5g}{}'.format(
                _to_float('bev_ctx_modulation_scale'),
                _to_float('bev_ctx_out_to_x'),
                _to_float('bev_ctx_out_delta_to_x'),
                _to_float('bev_ctx_context_to_x'),
                _to_float('bev_ctx_add_update_to_x'),
                _to_float('bev_ctx_mul_update_to_x'),
                _to_float('bev_ctx_x_abs_mean'),
                _to_float('bev_ctx_out_abs_mean'),
                _to_float('bev_ctx_out_delta_abs_mean'),
                iter_suffix,
            )
        )
        logger.info(
            '    bev_ctx film gamma_abs={:.5g} gamma_tanh={:.5g} gamma_sat={:.3g}  '
            'beta_abs={:.5g} beta_tanh={:.5g} beta_sat={:.3g}  '
            'mult[min/mean/max]={:.5g}/{:.5g}/{:.5g} dmult={:.5g}'.format(
                _to_float('bev_ctx_gamma_abs_mean'),
                _to_float('bev_ctx_gamma_tanh_abs_mean'),
                _to_float('bev_ctx_gamma_tanh_sat_frac'),
                _to_float('bev_ctx_beta_abs_mean'),
                _to_float('bev_ctx_beta_tanh_abs_mean'),
                _to_float('bev_ctx_beta_tanh_sat_frac'),
                _to_float('bev_ctx_modulation_mult_min'),
                _to_float('bev_ctx_modulation_mult_mean'),
                _to_float('bev_ctx_modulation_mult_max'),
                _to_float('bev_ctx_modulation_mult_abs_delta_mean'),
            )
        )
        return

    logger.info(
        '    bev_ctx beta={:.5f}  update/x={:.5g}  context/x={:.5g} out/x={:.5g}  '
        'x_abs={:.5g} context_abs={:.5g} update_abs={:.5g}  '
        'context_rms={:.5g} update_rms={:.5g}{}'.format(
            _to_float('bev_ctx_beta'),
            _to_float('bev_ctx_update_to_x'),
            _to_float('bev_ctx_context_to_x'),
            _to_float('bev_ctx_out_to_x'),
            _to_float('bev_ctx_x_abs_mean'),
            _to_float('bev_ctx_context_abs_mean'),
            _to_float('bev_ctx_update_abs_mean'),
            _to_float('bev_ctx_context_rms'),
            _to_float('bev_ctx_update_rms'),
            iter_suffix,
        )
    )


def train_one_epoch(model, optimizer, train_loader, model_func, lr_scheduler, accumulated_iter, optim_cfg,
                    rank, tbar, total_it_each_epoch, dataloader_iter, tb_log=None, leave_pbar=False, 
                    use_logger_to_record=False, logger=None, logger_iter_interval=50, cur_epoch=None, 
                    total_epochs=None, ckpt_save_dir=None, ckpt_save_time_interval=300, show_gpu_stat=False, use_amp=False):
    if total_it_each_epoch == len(train_loader):
        dataloader_iter = iter(train_loader)

    ckpt_save_cnt = 1
    start_it = accumulated_iter % total_it_each_epoch

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=optim_cfg.get('LOSS_SCALE_FP16', 2.0**16))
    
    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)
        data_time = common_utils.AverageMeter()
        batch_time = common_utils.AverageMeter()
        forward_time = common_utils.AverageMeter()
        losses_m = common_utils.AverageMeter()

    end = time.time()
    for cur_it in range(start_it, total_it_each_epoch):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(train_loader)
            batch = next(dataloader_iter)
            print('new iters')
        
        data_timer = time.time()
        cur_data_time = data_timer - end

        lr_scheduler.step(accumulated_iter, cur_epoch)

        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        if tb_log is not None:
            tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)

        model.train()
        optimizer.zero_grad()

        # propagate training progress so downstream modules (e.g. KD loss warmup) can use it
        batch['cur_epoch'] = int(cur_epoch) if cur_epoch is not None else 0
        batch['cur_iter_in_epoch'] = int(cur_it)
        batch['total_iters_per_epoch'] = int(total_it_each_epoch)
        batch['total_epochs'] = int(total_epochs) if total_epochs is not None else 0

        with torch.cuda.amp.autocast(enabled=use_amp):
            loss, tb_dict, disp_dict = model_func(model, batch)

        global _FIRST_NONFINITE_LOSS_LOGGED, _FIRST_NONFINITE_GRAD_LOGGED, _DETECT_ANOMALY_ARMED
        loss_finite = torch.isfinite(loss).all().item()
        if not loss_finite:
            if not _FIRST_NONFINITE_LOSS_LOGGED:
                _FIRST_NONFINITE_LOSS_LOGGED = True
                acc_display = int(accumulated_iter + 1)
                epoch_1b = int(cur_epoch) + 1 if cur_epoch is not None else -1
                msg = (
                    f'[TRAIN][FIRST_NONFINITE_LOSS] epoch(1-based)={epoch_1b}  '
                    f'cur_it_in_epoch={int(cur_it)}  global_acc_iter(与日志 Acc_iter 对齐)={acc_display}  '
                    f'accumulated_iter(本步 forward 前)={int(accumulated_iter)}  '
                    f'loss={loss.detach()}  tb_dict={_tb_dict_scalar_str(tb_dict)}'
                )
                if rank == 0:
                    if logger is not None:
                        logger.error(msg)
                    else:
                        print(msg, flush=True)
                want_anomaly = _optim_flag(optim_cfg, 'DETECT_ANOMALY_ON_FIRST_NAN', False) or (
                    os.environ.get('PCDET_DETECT_ANOMALY_ON_FIRST_NAN', '').strip() in ('1', 'true', 'True', 'yes', 'YES')
                )
                if want_anomaly and not _DETECT_ANOMALY_ARMED:
                    _DETECT_ANOMALY_ARMED = True
                    torch.autograd.set_detect_anomaly(True)
                    if rank == 0:
                        extra = '[TRAIN] torch.autograd.set_detect_anomaly(True) enabled for this and following backward passes (slow).'
                        if logger is not None:
                            logger.error(extra)
                        else:
                            print(extra, flush=True)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
        check_grad_finite = _optim_flag(optim_cfg, 'CHECK_GRAD_FINITE', True)
        grad_finite = (not check_grad_finite) or bool(torch.isfinite(grad_norm).item())

        # DDP safety: if any rank sees a non-finite loss or gradient, every rank skips the update.
        local_bad_step = torch.tensor(
            int((not loss_finite) or (not grad_finite)), device=loss.device, dtype=torch.int32
        )
        global_bad_step = bool(commu_utils.all_reduce(local_bad_step, op='max').item())

        if check_grad_finite and not grad_finite and not _FIRST_NONFINITE_GRAD_LOGGED:
            _FIRST_NONFINITE_GRAD_LOGGED = True
            if rank == 0 and logger is not None:
                logger.error(
                    '[TRAIN][FIRST_NONFINITE_GRAD] epoch(1-based)=%d  cur_it_in_epoch=%d  '
                    'global_acc_iter=%d  grad_norm=%s; skip optimizer step.'
                    % (
                        int(cur_epoch) + 1 if cur_epoch is not None else -1,
                        int(cur_it), int(accumulated_iter + 1), str(grad_norm.detach()),
                    )
                )

        if not global_bad_step:
            scaler.step(optimizer)
        else:
            if rank == 0 and logger is not None:
                logger.error(
                    '[TRAIN] Skip scaler.step (non-finite loss/gradient on at least one rank); '
                    'scaler.update() still called.'
                )
        scaler.update()

        accumulated_iter += 1
 
        cur_forward_time = time.time() - data_timer
        cur_batch_time = time.time() - end
        end = time.time()

        # average reduce
        avg_data_time = commu_utils.average_reduce_value(cur_data_time)
        avg_forward_time = commu_utils.average_reduce_value(cur_forward_time)
        avg_batch_time = commu_utils.average_reduce_value(cur_batch_time)

        # log to console and tensorboard
        if rank == 0:
            batch_size = batch.get('batch_size', None)
            
            data_time.update(avg_data_time)
            forward_time.update(avg_forward_time)
            batch_time.update(avg_batch_time)
            if loss_finite:
                losses_m.update(loss.item(), batch_size)
            else:
                losses_m.update(float('nan'), batch_size)

            disp_dict.update({
                'loss': loss.item() if loss_finite else float('nan'),
                'lr': cur_lr,
                'd_time': f'{data_time.val:.2f}({data_time.avg:.2f})',
                'f_time': f'{forward_time.val:.2f}({forward_time.avg:.2f})',
                'b_time': f'{batch_time.val:.2f}({batch_time.avg:.2f})',
            })
            
            if use_logger_to_record:
                if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                    trained_time_past_all = tbar.format_dict['elapsed']
                    second_each_iter = pbar.format_dict['elapsed'] / max(cur_it - start_it + 1, 1.0)

                    trained_time_each_epoch = pbar.format_dict['elapsed']
                    remaining_second_each_epoch = second_each_iter * (total_it_each_epoch - cur_it)
                    remaining_second_all = second_each_iter * ((total_epochs - cur_epoch) * total_it_each_epoch - cur_it)
                    
                    logger.info(
                        'Train: {:>4d}/{} ({:>3.0f}%) [{:>4d}/{} ({:>3.0f}%)]  '
                        'Loss: {loss.val:#.4g} ({loss.avg:#.3g})  '
                        'LR: {lr:.3e}  '
                        f'Time cost: {tbar.format_interval(trained_time_each_epoch)}/{tbar.format_interval(remaining_second_each_epoch)} ' 
                        f'[{tbar.format_interval(trained_time_past_all)}/{tbar.format_interval(remaining_second_all)}]  '
                        'Acc_iter {acc_iter:<10d}  '
                        'Data time: {data_time.val:.2f}({data_time.avg:.2f})  '
                        'Forward time: {forward_time.val:.2f}({forward_time.avg:.2f})  '
                        'Batch time: {batch_time.val:.2f}({batch_time.avg:.2f})'.format(
                            cur_epoch+1,total_epochs, 100. * (cur_epoch+1) / total_epochs,
                            cur_it,total_it_each_epoch, 100. * cur_it / total_it_each_epoch,
                            loss=losses_m,
                            lr=cur_lr,
                            acc_iter=accumulated_iter,
                            data_time=data_time,
                            forward_time=forward_time,
                            batch_time=batch_time
                            )
                    )
                    if logger is not None and 'rcnn_loss_prototype_align' in tb_dict:
                        logger.info(
                            '    rcnn_loss_prototype_align weighted=%.6f raw=%.6f'
                            % (
                                float(tb_dict['rcnn_loss_prototype_align']),
                                float(tb_dict.get('rcnn_loss_prototype_align_raw', tb_dict['rcnn_loss_prototype_align'])),
                            )
                        )

                    if logger is not None and 'kd_loss' in tb_dict:
                        logger.info(
                            '    det_loss=%.6f  kd_loss=%.6f  kd_weighted=%.6f  total=%.6f  kd_w=%.4f (warmup=%.3f)'
                            % (
                                float(tb_dict.get('det_loss', tb_dict.get('loss_det', 0.0))),
                                float(tb_dict['kd_loss']),
                                float(tb_dict.get('loss_kd_weighted', 0.0)),
                                float(loss.item()),
                                float(tb_dict.get('kd_effective_weight', 0.0)),
                                float(tb_dict.get('kd_warmup', 1.0)),
                            )
                        )

                    _log_fusion_stats(logger, tb_dict, accumulated_iter)
                    _log_bev_context_stats(logger, tb_dict, accumulated_iter)

                    if show_gpu_stat and accumulated_iter % (3 * logger_iter_interval) == 0:
                        # To show the GPU utilization, please install gpustat through "pip install gpustat"
                        gpu_info = os.popen('gpustat').read()
                        logger.info(gpu_info)
            else:
                pbar.update()
                pbar.set_postfix(dict(total_it=accumulated_iter))
                tbar.set_postfix(disp_dict)
                # tbar.refresh()
                if logger is not None and 'rcnn_loss_prototype_align' in tb_dict:
                    if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                        logger.info(
                            '    rcnn_loss_prototype_align weighted=%.6f raw=%.6f (iter %d)'
                            % (
                                float(tb_dict['rcnn_loss_prototype_align']),
                                float(tb_dict.get('rcnn_loss_prototype_align_raw', tb_dict['rcnn_loss_prototype_align'])),
                                accumulated_iter,
                            )
                        )
                if logger is not None and 'kd_loss' in tb_dict:
                    if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                        logger.info(
                            '    det_loss=%.6f  kd_loss=%.6f  kd_weighted=%.6f  total=%.6f  kd_w=%.4f (warmup=%.3f) (iter %d)'
                            % (
                                float(tb_dict.get('det_loss', tb_dict.get('loss_det', 0.0))),
                                float(tb_dict['kd_loss']),
                                float(tb_dict.get('loss_kd_weighted', 0.0)),
                                float(loss.item()),
                                float(tb_dict.get('kd_effective_weight', 0.0)),
                                float(tb_dict.get('kd_warmup', 1.0)),
                                accumulated_iter,
                            )
                        )

                if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                    _log_fusion_stats(logger, tb_dict, accumulated_iter)
                    _log_bev_context_stats(logger, tb_dict, accumulated_iter)

            if tb_log is not None and loss_finite:
                tb_log.add_scalar('train/loss', loss, accumulated_iter)
                tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)
            
            # save intermediate ckpt every {ckpt_save_time_interval} seconds         
            time_past_this_epoch = pbar.format_dict['elapsed']
            if time_past_this_epoch // ckpt_save_time_interval >= ckpt_save_cnt:
                ckpt_name = ckpt_save_dir / 'latest_model'
                save_checkpoint(
                    checkpoint_state(model, optimizer, cur_epoch, accumulated_iter), filename=ckpt_name,
                )
                logger.info(f'Save latest model to {ckpt_name}')
                ckpt_save_cnt += 1
                
    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_model(model, optimizer, train_loader, model_func, lr_scheduler, optim_cfg,
                start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir, train_sampler=None,
                lr_warmup_scheduler=None, ckpt_save_interval=1, max_ckpt_save_num=50,
                merge_all_iters_to_one_epoch=False, use_amp=False,
                use_logger_to_record=False, logger=None, logger_iter_interval=None, ckpt_save_time_interval=None, show_gpu_stat=False, cfg=None):
    accumulated_iter = start_iter

    # use for disable data augmentation hook
    hook_config = cfg.get('HOOK', None) 
    augment_disable_flag = False

    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        total_it_each_epoch = len(train_loader)
        if merge_all_iters_to_one_epoch:
            assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
            train_loader.dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)
            total_it_each_epoch = len(train_loader) // max(total_epochs, 1)

        dataloader_iter = iter(train_loader)
        for cur_epoch in tbar:
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch)

            # train one epoch
            if lr_warmup_scheduler is not None and cur_epoch < optim_cfg.WARMUP_EPOCH:
                cur_scheduler = lr_warmup_scheduler
            else:
                cur_scheduler = lr_scheduler
            
            augment_disable_flag = disable_augmentation_hook(hook_config, dataloader_iter, total_epochs, cur_epoch, cfg, augment_disable_flag, logger)
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loader, model_func,
                lr_scheduler=cur_scheduler,
                accumulated_iter=accumulated_iter, optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter=dataloader_iter, 
                
                cur_epoch=cur_epoch, total_epochs=total_epochs,
                use_logger_to_record=use_logger_to_record, 
                logger=logger, logger_iter_interval=logger_iter_interval,
                ckpt_save_dir=ckpt_save_dir, ckpt_save_time_interval=ckpt_save_time_interval, 
                show_gpu_stat=show_gpu_stat,
                use_amp=use_amp
            )

            # save trained model
            trained_epoch = cur_epoch + 1
            if trained_epoch % ckpt_save_interval == 0 and rank == 0:

                ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                ckpt_list.sort(key=os.path.getmtime)

                if ckpt_list.__len__() >= max_ckpt_save_num:
                    for cur_file_idx in range(0, len(ckpt_list) - max_ckpt_save_num + 1):
                        os.remove(ckpt_list[cur_file_idx])

                ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d' % trained_epoch)
                save_checkpoint(
                    checkpoint_state(model, optimizer, trained_epoch, accumulated_iter), filename=ckpt_name,
                )


def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()  # ordered dict
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(model=None, optimizer=None, epoch=None, it=None):
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    try:
        import pcdet
        version = 'pcdet+' + pcdet.__version__
    except:
        version = 'none'

    return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state, 'version': version}


def save_checkpoint(state, filename='checkpoint'):
    if False and 'optimizer_state' in state:
        optimizer_state = state['optimizer_state']
        state.pop('optimizer_state', None)
        optimizer_filename = '{}_optim.pth'.format(filename)
        if torch.__version__ >= '1.4':
            torch.save({'optimizer_state': optimizer_state}, optimizer_filename, _use_new_zipfile_serialization=False)
        else:
            torch.save({'optimizer_state': optimizer_state}, optimizer_filename)

    filename = '{}.pth'.format(filename)
    if torch.__version__ >= '1.4':
        torch.save(state, filename, _use_new_zipfile_serialization=False)
    else:
        torch.save(state, filename)


def disable_augmentation_hook(hook_config, dataloader, total_epochs, cur_epoch, cfg, flag, logger):
    """
    This hook turns off the data augmentation during training.
    """
    if hook_config is not None:
        DisableAugmentationHook = hook_config.get('DisableAugmentationHook', None)
        if DisableAugmentationHook is not None:
            num_last_epochs = DisableAugmentationHook.NUM_LAST_EPOCHS
            if (total_epochs - num_last_epochs) <= cur_epoch and not flag:
                DISABLE_AUG_LIST = DisableAugmentationHook.DISABLE_AUG_LIST
                dataset_cfg=cfg.DATA_CONFIG
                logger.info(f'Disable augmentations: {DISABLE_AUG_LIST}')
                dataset_cfg.DATA_AUGMENTOR.DISABLE_AUG_LIST = DISABLE_AUG_LIST
                dataloader._dataset.data_augmentor.disable_augmentation(dataset_cfg.DATA_AUGMENTOR)
                flag = True
    return flag