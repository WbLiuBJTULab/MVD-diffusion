"""Training loop for MVD-diffusion (invoked from train.py)."""
import os
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import numpy as np
from tqdm import tqdm

from utils.diffusion_utils import get_betas
from utils.experiment_utils import setup_logging, setup_output_subdirs
from utils.visualize import export_to_pc_batch
from utils.loggers import MetricLogger
from datasets.data_utils import build_dataloader


def run_training(gpu, cfg, output_dir, train_dataset, noises_init):
    """Run the training loop.

    Args:
        gpu: GPU index (None for CPU / DataParallel).
        cfg: structured configuration.
        output_dir: directory for logs and checkpoints.
        train_dataset: training dataset.
        noises_init: pre-allocated per-sample noise tensor.
    """
    from utils.experiment_utils import set_seed
    set_seed(cfg.train)
    logger = setup_logging(output_dir)

    num_views = cfg.data.num_views
    mdm_enabled = cfg.mdm.enabled
    mdm_views = cfg.mdm.views if mdm_enabled else 0
    # JMTP off: generative mode (denoise the full cloud, no observed-view prefix).
    jmtp_enabled = cfg.get('jmtp', {}).get('enabled', True)

    should_diag = (gpu == 0) if cfg.distributed.distribution_type == 'multi' else True
    if should_diag:
        outf_syn, = setup_output_subdirs(output_dir, 'syn')
        metric_logger = MetricLogger(
            output_dir,
            tensorboard=cfg.logging.tensorboard,
            csv=cfg.logging.csv,
        )
    else:
        metric_logger = None

    if cfg.distributed.distribution_type == 'multi':
        if cfg.distributed.dist_url == 'env://' and cfg.distributed.rank == -1:
            cfg.distributed.rank = int(os.environ['RANK'])

        ngpus_per_node = torch.cuda.device_count()
        base_rank = cfg.distributed.rank * ngpus_per_node
        cfg.distributed.rank = base_rank + gpu
        dist.init_process_group(
            backend=cfg.distributed.dist_backend,
            init_method=cfg.distributed.dist_url,
            world_size=cfg.distributed.world_size * ngpus_per_node,
            rank=cfg.distributed.rank,
        )

        cfg.train.bs = int(cfg.train.bs / ngpus_per_node)
        cfg.data.workers = 0

        cfg.train.saveIter = int(cfg.train.saveIter / ngpus_per_node)
        cfg.train.diagIter = int(cfg.train.diagIter / ngpus_per_node)
        cfg.train.vizIter = int(cfg.train.vizIter / ngpus_per_node)

    train_dataloader, train_sampler = build_dataloader(train_dataset, cfg, split='train')

    # Delay import to avoid loading CUDA extensions when only parsing args.
    from model.factory import build_diffusion_pipeline
    from model.diffusion.pipeline import get_gradient_norm

    betas = get_betas(
        cfg.diffusion.schedule_type,
        cfg.diffusion.beta_start,
        cfg.diffusion.beta_end,
        cfg.diffusion.time_num,
    )
    model = build_diffusion_pipeline(cfg, betas)

    if cfg.distributed.distribution_type == 'multi':
        def _transform_(m):
            return nn.parallel.DistributedDataParallel(
                m, device_ids=[gpu], output_device=gpu)
        torch.cuda.set_device(gpu)
        model.cuda(gpu)
        model.multi_gpu_wrapper(_transform_)
    elif cfg.distributed.distribution_type == 'single':
        def _transform_(m):
            return nn.parallel.DataParallel(m)
        model = model.cuda()
        model.multi_gpu_wrapper(_transform_)
    elif gpu is not None:
        torch.cuda.set_device(gpu)
        model = model.cuda(gpu)
    else:
        raise ValueError("distribution_type must be 'multi', 'single', or have a gpu index")

    if should_diag:
        logger.info(cfg)

    # Optional MDM initialization from a pretrain checkpoint (tools/pretrain_mdm.py);
    # missing or shape-mismatched keys are skipped, and mdm.freeze_epochs keeps the
    # pretrained MDM frozen for the first N epochs.
    mdm_freeze_epochs = 0
    if mdm_enabled:
        pretrain_path = cfg.mdm.get('pretrained', '') or ''
        if pretrain_path and os.path.exists(pretrain_path):
            state = torch.load(pretrain_path, map_location='cpu')
            mdm_state = state.get('mdm_state', state)
            mdm_target = getattr(model.mdm_module, 'module', model.mdm_module)
            target_sd = mdm_target.state_dict()
            kept, skipped = {}, []
            for k, v in mdm_state.items():
                if k in target_sd and target_sd[k].shape != v.shape:
                    skipped.append(k)
                else:
                    kept[k] = v
            mdm_target.load_state_dict(kept, strict=False)
            logger.info(f'Loaded pretrained MDM from {pretrain_path}')
            if skipped:
                logger.info(f'Skipped shape-mismatched MDM keys: {skipped}')
            mdm_freeze_epochs = int(cfg.mdm.get('freeze_epochs', 0) or 0)
            if mdm_freeze_epochs > 0:
                for p in mdm_target.parameters():
                    p.requires_grad = False
                logger.info(f'MDM frozen for the first {mdm_freeze_epochs} epochs')

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.decay,
        betas=(cfg.train.beta1, 0.999),
    )
    lr_scheduler = optim.lr_scheduler.ExponentialLR(optimizer, cfg.train.lr_gamma)

    start_epoch = 0
    resume_path = cfg.test.get('model', '')
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location='cpu')
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        if 'scheduler_state' in ckpt:
            lr_scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt.get('epoch', -1) + 1
        logger.info(f'Resumed from {resume_path} at epoch {start_epoch}')

    global_step = start_epoch * len(train_dataloader)

    for epoch in range(start_epoch, cfg.train.niter):
        if cfg.distributed.distribution_type == 'multi':
            train_sampler.set_epoch(epoch)

        if mdm_freeze_epochs and epoch == mdm_freeze_epochs:
            mdm_target = getattr(model.mdm_module, 'module', model.mdm_module)
            for p in mdm_target.parameters():
                p.requires_grad = True
            logger.info('MDM unfrozen')

        lr_scheduler.step(epoch)

        # Linear warmup for the completion (CD) loss weight.
        cd_weight_scale = 1.0
        completion_cfg = getattr(cfg.train, 'completion_loss', None)
        if completion_cfg is not None and completion_cfg.get('enabled', False):
            warmup_start = completion_cfg.get('warmup_start', 0)
            warmup_ramp = completion_cfg.get('warmup_ramp', 0)
            if epoch < warmup_start:
                cd_weight_scale = 0.0
            elif warmup_ramp > 0:
                cd_weight_scale = min(1.0, (epoch - warmup_start) / warmup_ramp)

        # Linear KL annealing for the MDM VAE.
        kl_weight_scale = 1.0
        mdm_vae_cfg = getattr(cfg.mdm, 'vae', None) if mdm_enabled else None
        if mdm_vae_cfg is not None and mdm_vae_cfg.get('use_kl_loss', False):
            kl_warmup_start = mdm_vae_cfg.get('kl_warmup_start', 0)
            kl_warmup_ramp = mdm_vae_cfg.get('kl_warmup_ramp', 0)
            if epoch < kl_warmup_start:
                kl_weight_scale = 0.0
            elif kl_warmup_ramp > 0:
                kl_weight_scale = min(1.0, (epoch - kl_warmup_start) / kl_warmup_ramp)

        pbar = tqdm(train_dataloader, desc=f'Epoch {epoch}/{cfg.train.niter}')
        for i, data in enumerate(pbar):
            # Sample distinct views per sample (without replacement) for the
            # JMTP and MDM slots.
            randind_max = max(num_views, mdm_views)
            randind_num = np.random.choice(randind_max, size=(num_views,), replace=False)
            randind_mdm = np.random.choice(randind_max, size=(mdm_views,), replace=False)

            x = data['complete_point'].transpose(1, 2)
            sv_x_list = []
            sv_mdm_list = []
            for j in range(num_views):
                sv_x_list.append(data['partial_point'][:, randind_num[j]].transpose(1, 2))
                sv_x_list[j] = torch.cat((sv_x_list[j], x[:, :, cfg.data.svpoints:]), dim=-1)
            for j in range(mdm_views):
                sv_mdm_list.append(data['partial_point'][:, randind_mdm[j]].transpose(1, 2))

            noises_batch = noises_init[data['idx']].transpose(1, 2)

            device = next(model.parameters()).device
            for j in range(num_views):
                sv_x_list[j] = sv_x_list[j].to(device)
            for j in range(mdm_views):
                sv_mdm_list[j] = sv_mdm_list[j].to(device)
            noises_batch = noises_batch.to(device)

            loss = model.train_step(
                sv_x_list,
                sv_mdm_list if mdm_enabled else None,
                noises_batch,
                gt_full=x.to(device),
                completion_weight_scale=cd_weight_scale,
                kl_weight_scale=kl_weight_scale,
            ).mean()
            optimizer.zero_grad()
            loss.backward()

            netp_norm, netgrad_norm = get_gradient_norm(model)
            if cfg.train.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()

            loss_components = getattr(model, '_last_loss_components', None) or {}
            component_str = ''.join(
                ',   {}: {:>10.4f}'.format(k, v) for k, v in loss_components.items()
            )
            # MDM health stats; posterior collapse shows up as kl -> 0 with mu -> 0.
            mdm_stats = getattr(model, '_last_mdm_stats', None) or {}
            mdm_str = ''.join(
                ',   mdm_{}: {:>10.4f}'.format(k, v) for k, v in mdm_stats.items()
            )

            if i % cfg.train.print_freq == 0 and should_diag:
                logger.info(
                    '[{:>3d}/{:>3d}][{:>3d}/{:>3d}]    loss: {:>10.4f},    '
                    'netpNorm: {:>10.2f},   netgradNorm: {:>10.2f}{}{}'.format(
                        epoch, cfg.train.niter, i, len(train_dataloader),
                        loss.item(), netp_norm, netgrad_norm, component_str,
                        mdm_str,
                    )
                )
                if metric_logger is not None:
                    metric_logger.log_scalar('train/loss', loss.item(), global_step)
                    metric_logger.log_scalar('train/netpNorm', netp_norm, global_step)
                    metric_logger.log_scalar('train/netgradNorm', netgrad_norm, global_step)
                    for k, v in loss_components.items():
                        metric_logger.log_scalar(f'train/loss_{k}', v, global_step)
                    for k, v in mdm_stats.items():
                        metric_logger.log_scalar(f'train/mdm_{k}', v, global_step)
            global_step += 1

        # Save before diag/viz so the checkpoint is on disk if sampling crashes.
        if (epoch + 1) % cfg.train.saveIter == 0:
            if should_diag:
                save_dict = {
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': lr_scheduler.state_dict(),
                    'rng_state': torch.get_rng_state(),
                }
                if torch.cuda.is_available():
                    save_dict['cuda_rng_state'] = torch.cuda.get_rng_state_all()
                ckpt_path = '%s/epoch_%d.pth' % (output_dir, epoch)
                torch.save(save_dict, ckpt_path)
                # Keep a latest.pth pointer so resume never needs an epoch number.
                shutil.copyfile(ckpt_path, os.path.join(output_dir, 'latest.pth'))

            if cfg.distributed.distribution_type == 'multi':
                dist.barrier()
                map_location = {'cuda:%d' % 0: 'cuda:%d' % gpu}
                model.load_state_dict(
                    torch.load('%s/epoch_%d.pth' % (output_dir, epoch), map_location=map_location)['model_state'])

        if (epoch + 1) % cfg.train.diagIter == 0 and should_diag:
            logger.info('Diagnosis:')
            x_range = [x.min().item(), x.max().item()]
            kl_stats = model.all_kl(
                sv_x_list,
                sv_mdm_list if mdm_enabled else None,
                gt_full=x.to(next(model.parameters()).device),
            )
            logger.info(
                '      [{:>3d}/{:>3d}]    '
                'x_range: [{:>10.4f}, {:>10.4f}],   '
                'total_bpd_b: {:>10.4f},    '
                'terms_bpd: {:>10.4f},  '
                'prior_bpd_b: {:>10.4f}    '
                'mse_bt: {:>10.4f}  '.format(
                    epoch, cfg.train.niter, *x_range,
                    kl_stats['total_bpd_b'].item(),
                    kl_stats['terms_bpd'].item(),
                    kl_stats['prior_bpd_b'].item(),
                    kl_stats['mse_bt'].item(),
                )
            )

        if (epoch + 1) % cfg.train.vizIter == 0 and should_diag:
            logger.info('Generation: eval')
            model.eval()
            with torch.no_grad():
                # Training-time diagnostic: sample from a single anchor view (list form).
                x_gen_eval = model.sample(
                    [sv_x_list[0][:, :, :cfg.data.svpoints]],
                    clip_denoised=False,
                    sep=True,
                ).detach().cpu()
                if jmtp_enabled:
                    # Constrained mode returns only the missing part; prepend the
                    # observed view for visualization.
                    x_gen_eval = torch.cat([
                        sv_x_list[0][:, :, :cfg.data.svpoints].cpu(),
                        x_gen_eval,
                    ], dim=-1)

                gen_stats = [x_gen_eval.mean(), x_gen_eval.std()]
                gen_eval_range = [x_gen_eval.min().item(), x_gen_eval.max().item()]
                logger.info(
                    '      [{:>3d}/{:>3d}]  '
                    'eval_gen_range: [{:>10.4f}, {:>10.4f}]     '
                    'eval_gen_stats: [mean={:>10.4f}, std={:>10.4f}]      '.format(
                        epoch, cfg.train.niter, *gen_eval_range, *gen_stats,
                    )
                )

                export_to_pc_batch(
                    '%s/epoch_%03d_samples_eval' % (outf_syn, epoch),
                    (x_gen_eval.transpose(1, 2)).numpy() * 3,
                )
                # In generative mode sv_x_list[0] holds an observed view, so export x as GT.
                gt_export = sv_x_list[0].detach().cpu() if jmtp_enabled else x
                export_to_pc_batch(
                    '%s/epoch_%03d_ground_truth' % (outf_syn, epoch),
                    (gt_export.transpose(1, 2)).numpy() * 3,
                )
                export_to_pc_batch(
                    '%s/epoch_%03d_partial' % (outf_syn, epoch),
                    (sv_x_list[0][:, :, :cfg.data.svpoints].transpose(1, 2).detach().cpu()).numpy() * 3,
                )
            model.train()

    if metric_logger is not None:
        metric_logger.close()

    if cfg.distributed.distribution_type == 'multi':
        dist.destroy_process_group()
    print('finished')
