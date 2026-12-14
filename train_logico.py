import torch
import os
import warnings
import argparse
import json
from utils.training_state import restore_state, save_state
from utils.utils import setup_seed, get_logger, get_dinov3_weight_name, WarmCosineScheduler
from dinov3.hub.backbones import load_dinov3_model
from utils.dataset import get_data_transforms, load_anomaly_detection_dataset, LOCODatasetWithSeg, ADDatasetWithSeg
import yaml
from easydict import EasyDict
from models import LogiCo
from utils.syn import CombSynthesizer, build_occurrence_ranges
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from utils.metrics import compute_imagewise_log_metrics, compute_imagewise_metrics, compute_pixelwise_metrics, metrics2str

warnings.filterwarnings("ignore")


def make_train_synthesizer(config, train_data):
    policies = dict(config.synthesizer.configs)
    delete_gt = config.get('delete_gt', 'original')
    if delete_gt == 'occurrence_union':
        train_seg_paths = [sample[1] for sample in train_data.samples if sample[4] == 0]
        ranges = build_occurrence_ranges(train_seg_paths, config.image_size)
        policies['DeleteComponents'] = dict(policies['DeleteComponents'] or {}, occurrence_ranges=ranges)
    elif delete_gt != 'original':
        raise ValueError(f'Unknown delete_gt mode: {delete_gt}')
    return CombSynthesizer(**dict(config.synthesizer, configs=policies), num_cls=len(config.comp_names))


def main(args):

    setup_seed(args.seed)

    data_path = os.path.join(args.data_root, args.dataset, args.category)

    with open(os.path.join(args.config_root, 'train', '{}.yaml'.format(args.dataset))) as f:
        config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))

    with open(os.path.join(args.config_root, "segmentations", args.dataset, '{}.yaml'.format(args.category))) as f:
        config_segmentations = EasyDict(yaml.load(f, Loader=yaml.FullLoader))

    config.comp_names = config_segmentations['prompts']

    if getattr(args, 'delete_gt', None) is not None:
        config.delete_gt = args.delete_gt
    print_fn(config)
    data_transform, gt_transform = get_data_transforms(config.image_size)

    if args.dataset == 'mvtec_loco':
        train_data = LOCODatasetWithSeg(root=data_path, image_size=config.image_size,
                                        transform=data_transform, gt_transform=gt_transform,
                                        phase="train")

        validation_data = LOCODatasetWithSeg(root=data_path,  image_size=config.image_size,
                                       transform=data_transform, gt_transform=gt_transform,
                                       phase="validation")

        if not args.fixed_epoch_only:
            test_data = LOCODatasetWithSeg(root=data_path, image_size=config.image_size,
                                          transform=data_transform, gt_transform=gt_transform,
                                          phase="test")
    else:
        seg_path = os.path.join(args.data_root, "{}_segmentations".format(args.dataset), args.category)
        train_samples, validation_samples = load_anomaly_detection_dataset(args.dataset, data_path, seg_path, split='train',
                                        val_proportion = config.val_proportion)

        train_data = ADDatasetWithSeg(root=data_path, samples=train_samples,
                                       image_size=config.image_size, transform=data_transform, gt_transform=gt_transform,
                                        phase="train")

        validation_data = ADDatasetWithSeg(root=data_path,  samples=validation_samples,
                                        image_size=config.image_size, transform=data_transform, gt_transform=gt_transform,
                                         phase="validation")

        if not args.fixed_epoch_only:
            test_samples = load_anomaly_detection_dataset(args.dataset, data_path, seg_path, split='test')
            test_data = ADDatasetWithSeg(root=data_path, samples=test_samples,
                                         image_size=config.image_size, transform=data_transform, gt_transform=gt_transform,
                                         phase="test")

    synthesizer = make_train_synthesizer(config, train_data)
    encoder = load_dinov3_model(config.encoder, pretrained_weight_path=os.path.join(args.ckpt_root, get_dinov3_weight_name(config.encoder)))
    encoder.name = config.encoder
    encoder.to(device)
    encoder.eval()
    
    train_data.extract_feats(encoder, config.encoder_target_layers, config.encoder_feat_stride, config.encoder_feat_dim,
                             use_aggregate_features = config.use_aggregate_features, device=device)
    if not args.component_baseline and not args.fixed_epoch_only:
        test_data.extract_feats(encoder, config.encoder_target_layers, config.encoder_feat_stride, config.encoder_feat_dim,
                                use_aggregate_features = config.use_aggregate_features, device=device)
    validation_data.extract_feats(encoder, config.encoder_target_layers, config.encoder_feat_stride, config.encoder_feat_dim,
                            use_aggregate_features = config.use_aggregate_features, device=device)

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last = True)
    if not args.fixed_epoch_only:
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=4)
    validation_dataloader = torch.utils.data.DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = LogiCo(**config.model,
                   encoder=encoder,
                   comp_num=len(config.comp_names),
                   encoder_feat_dim= config.encoder_feat_dim,
                   device = device)

    if args.component_baseline:
        model.load_ckpt(args.component_baseline)
        model.enable_component_correction()
        bank_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size,
                                                  shuffle=False, drop_last=False)
        model.build_component_bank(bank_loader)

    optimizer = torch.optim.AdamW(model.get_trainable_params(), lr = 2e-4, weight_decay = 1e-4)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-4, final_value=1e-4, total_iters = config.total_epochs * len(train_dataloader), warmup_iters=100)

    best_metrics = None
    start_epoch = 0
    if args.save_training_state or args.resume:
        state_path = os.path.join(args.save_dir, args.dataset, args.category, "training_state.pt")
        identity = dict(config=json.loads(json.dumps(config)), seed=args.seed, batch_size=args.batch_size,
                        fixed_epoch_only=args.fixed_epoch_only, category=args.category, dataset=args.dataset,
                        samples=[str(sample[0]) for sample in train_data.samples])
        if args.resume:
            start_epoch, best_metrics = restore_state(state_path, model, optimizer, lr_scheduler, identity)
            print_fn(f"Restored training through epoch {start_epoch}")

    for epoch in range(start_epoch, config.total_epochs):
        model.train()
        loss_list = []

        log_rocen_loss_list = []
        str_rocen_loss_list = []
        discriminator_loss_list = []

        for data in train_dataloader:

            anomaly_seg_map, masks = synthesizer(data['seg_map'])
            data['anomaly_seg_map'] = anomaly_seg_map
            data['masks'] = masks
            if args.component_baseline:
                from models.component_correction import edited_features
                data['anomaly_feat'] = edited_features(data['feat'], data['seg_map'], anomaly_seg_map)
                data['masks'] = (data['seg_map'] != anomaly_seg_map).float()
            log_recon_loss, str_recon_loss, discriminator_loss = model.get_losses(data)
            loss = log_recon_loss + str_recon_loss + discriminator_loss

            optimizer.zero_grad()
            loss.backward()
            if args.component_baseline:
                nn.utils.clip_grad_norm_(model.component_correction.parameters(), max_norm=0.1)
            else:
                nn.utils.clip_grad_norm(model.CRN.parameters(), max_norm=0.1)
                nn.utils.clip_grad_norm(model.SRN.parameters(), max_norm=0.1)
            optimizer.step()

            loss_list.append(loss.item())
            log_rocen_loss_list.append(log_recon_loss.item())
            str_rocen_loss_list.append(str_recon_loss.item())
            discriminator_loss_list.append(discriminator_loss.item())
            lr_scheduler.step()

        print_fn('epoch [{}/{}], loss: {:.4f}, log-recon-loss: {:.4f}, str-recon-loss: {:.4f}, discriminator-loss: {:.4f}'.format(epoch + 1, config.total_epochs,
            np.mean(loss_list), np.mean(log_rocen_loss_list), np.mean(str_rocen_loss_list), np.mean(discriminator_loss_list)))

        if (epoch + 1) % config.evaluation_frep == 0 or epoch + 1 == config.total_epochs:
            if args.component_baseline or args.fixed_epoch_only:
                model.eval()
                model.get_scores_mean_and_std(validation_dataloader)
                name = (f'LogiCo_epoch_{epoch + 1}_ckpt.pkl' if epoch + 1 == config.total_epochs
                        else 'LogiCo_latest_ckpt.pkl')
                checkpoint = os.path.join(args.save_dir, args.dataset, args.category, name)
                model.save_ckpt(checkpoint + '.tmp')
                os.replace(checkpoint + '.tmp', checkpoint)
            else:
                best_metrics = evaluation(args, model, validation_dataloader, test_dataloader,
                                          best_metrics, epoch + 1, max_ratio=config.max_ratio,
                                          resize_mask=config.resize_mask)
            if args.save_training_state or args.resume:
                save_state(state_path, model, optimizer, lr_scheduler, epoch + 1, best_metrics, identity)


def evaluation(args, model, validation_dataloader, test_dataloader, best_metrics, epoch, max_ratio=0, resize_mask = None):

    model.eval()
    model.get_scores_mean_and_std(validation_dataloader)

    img_paths = []
    gt_image_list = []
    pr_image_list = []
    gt_pixel_list = []
    pr_pixel_list = []

    with torch.no_grad():

        for data in test_dataloader:
            anomaly_map = model(data)
            gt = data['gt']

            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0

            if resize_mask is not None:
                anomaly_map = F.interpolate(anomaly_map, size=resize_mask, mode='bilinear', align_corners=False)
                gt = F.interpolate(gt, size=resize_mask, mode='nearest')

            gt_image_list.append(data['label'])
            gt_pixel_list.append(gt)
            pr_pixel_list.append(anomaly_map)

            if max_ratio == 0:
                sp_score = torch.max(anomaly_map.flatten(1), dim=1)[0]
            else:
                anomaly_map = anomaly_map.flatten(1)
                sp_score = torch.sort(anomaly_map, dim=1, descending=True)[0][:, :int(anomaly_map.shape[1] * max_ratio)]
                sp_score = sp_score.mean(dim=1)

            pr_image_list.append(sp_score)
            img_paths.extend(data['image_path'])

        gt_image_list = torch.cat(gt_image_list).flatten().cpu().numpy()
        pr_image_list = torch.cat(pr_image_list).flatten().cpu().numpy()
        gt_pixel_list = torch.cat(gt_pixel_list).squeeze(1).cpu().numpy()
        pr_pixel_list = torch.cat(pr_pixel_list).squeeze(1).cpu().numpy()

    if args.dataset == 'mvtec_loco':
        results = compute_imagewise_log_metrics(pr_image_list = pr_image_list, gt_image_list = gt_image_list, img_paths = img_paths)
    else:
        results = compute_imagewise_metrics(pr_image_list = pr_image_list, gt_image_list = gt_image_list)
        results.update(compute_pixelwise_metrics(pr_pixel_list = pr_pixel_list, gt_pixel_list = gt_pixel_list, metrics_name= ['pAUC']))

    print_fn('{}: {}'.format(args.category, metrics2str(results)))

    if best_metrics is None or np.mean([best_metrics[key] for key in best_metrics]) < np.mean([results[key] for key in results]):
        best_metrics = results
        model.save_ckpt(os.path.join(args.save_dir, args.dataset, args.category, 'LogiCo_best_ckpt.pkl'))

    print_fn(
        'Best Metrics: {}'.format(metrics2str(best_metrics)))

    model.save_ckpt(os.path.join(args.save_dir, args.dataset, args.category, f'LogiCo_epoch_{epoch}_ckpt.pkl'))
    return best_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_root', type=str, default='data', help='Dataset directory.')
    parser.add_argument('--ckpt_root', type=str, default='ckpt', help='Checkpoint directory.')
    parser.add_argument('--config_root', type=str, default='configs', help='Configuration file directory.')
    parser.add_argument('--dataset', type=str, default=r'mvtec_loco', choices=['mvtec_loco', 'mvtec', 'visa', 'realiad'])
    parser.add_argument('--category', type=str, default='breakfast_box', help='Image category.')
    parser.add_argument('--save_dir', type=str, default='saved_results')
    parser.add_argument('--batch_size', type=int, default = 14)
    parser.add_argument('--seed', type=int, default = 42)
    parser.add_argument('--fixed_epoch_only', action='store_true',
                        help='Calibrate on normal validation only and save the final epoch without test selection.')
    parser.add_argument('--save_training_state', action='store_true',
                        help='Save a rolling training state at each evaluation boundary.')
    parser.add_argument('--resume', action='store_true',
                        help='Resume a trusted training_state.pt in this output folder and keep saving it.')
    parser.add_argument('--delete_gt', choices=['original', 'occurrence_union'],
                        help='Override the configured whole-class deletion training target.')
    parser.add_argument('--component_baseline', help='Freeze a baseline and train its component correction.')
    args = parser.parse_args()
    if args.dataset == "mvtec_loco" and args.fixed_epoch_only and args.delete_gt is None:
        parser.error("Select --delete_gt original or --delete_gt occurrence_union for a fixed-epoch run.")
    if args.component_baseline and (args.save_training_state or args.resume):
        parser.error('Training-state recovery supports standard LogiCo only.')
    output = os.path.join(args.save_dir, args.dataset, args.category)
    if args.resume and not os.path.isfile(os.path.join(output, 'training_state.pt')):
        parser.error('Missing training_state.pt in the selected output folder.')
    if (args.fixed_epoch_only or args.save_training_state) and not args.resume:
        if os.path.isdir(output) and os.listdir(output):
            parser.error('Choose a fresh --save_dir or resume the existing run.')
    if args.component_baseline:
        output = os.path.join(args.save_dir, args.dataset, args.category)
        if os.path.isdir(output) and os.listdir(output):
            parser.error('Use a fresh --save_dir for component training to preserve existing checkpoints.')
        if args.batch_size < 2:
            parser.error('Component synthesis requires batch size >= 2.')
    logger = get_logger(os.path.join(args.save_dir, args.dataset, args.category))
    print_fn = logger.info
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    main(args)
