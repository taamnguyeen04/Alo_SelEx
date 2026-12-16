import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repo root
from config import dino_v1

import argparse
import os
import subprocess

from torch.utils.data import DataLoader
import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.optim import SGD, lr_scheduler
from project_utils.cluster_utils import mixed_eval, AverageMeter
if dino_v1:
    from models import vision_transformer as vits
else:
    from models import vision_transformer2 as vits


from project_utils.general_utils import init_experiment, get_mean_lr, str2bool, get_dino_head_weights

from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits

from tqdm import tqdm

from torch.nn import functional as F

from project_utils.cluster_and_log_utils import log_accs_from_preds
from config import exp_root, dino_pretrain_path, dino_pretrain_path2, dataset_configs
from matplotlib import pyplot as plt
from methods.clustering.faster_mix_k_means_pytorch import K_Means as SemiSupKMeans

from kmeans_pytorch import kmeans
import json
import time
from prototail.selex_bridge import uq_positions

# selex-prototail-v1: module-level device (was only defined under __main__) so the
# trainer is importable and runs on CPU for the smoke test; identical on GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
FIX_VERSION = 'selex-prototail-v1'


def _autocast(enabled):
    use = bool(enabled) and device.type == 'cuda'
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast('cuda', dtype=torch.float16, enabled=use)
    return torch.cuda.amp.autocast(enabled=use)


def _make_grad_scaler(enabled):
    use = bool(enabled) and device.type == 'cuda'
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=use)
    return torch.cuda.amp.GradScaler(enabled=use)

# TODO: Debug
import warnings
import math
warnings.filterwarnings("ignore")


class LabelSmoothingLoss(torch.nn.Module):
    def __init__(self, epsilon=0.1, num_classes=2):
        super(LabelSmoothingLoss, self).__init__()
        self.epsilon = epsilon
        self.num_classes = num_classes

    def forward(self, input, target, similarity,smoothing = 0.5):
        target_smooth = F.one_hot(target,input.size(1)).float()*(1-smoothing) +smoothing*similarity#F.one_hot(similarity,input.size(1)).float()#s1/input.size(0)#coef# / self.num_classes
        return torch.nn.CrossEntropyLoss()(input, target_smooth)




class SupConLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    From: https://github.com/HobbitLong/SupContrast"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None,is_code=False):#, smoothing=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        if is_code:
            dist = torch.cdist(anchor_feature, contrast_feature)
            dist=-dist/(dist.sum(dim=1)+1e-10)
        else:
            dist = -torch.cdist(anchor_feature, contrast_feature)

        anchor_dot_contrast = torch.div(dist, self.temperature)

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for i in range(self.n_views)]


def info_nce_logits(features, confusion_factor, args,is_code=False):

    b_ = 0.5 * int(features.size(0))
    labels = torch.cat([torch.arange(b_) for i in range(args.n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)

    features = F.normalize(features, dim=1)
    if is_code:
        dist=torch.cdist(features, features,p=2)
        similarity_matrix =-dist/(dist.sum(dim=1)+1e-10)
    else:
        similarity_matrix=-torch.cdist(features, features)
    # assert similarity_matrix.shape == (
    #     self.args.n_views * self.args.batch_size, self.args.n_views * self.args.batch_size)
    # assert similarity_matrix.shape == labels.shape

    # discard the main diagonal from both: labels and similarities matrix
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
    # assert similarity_matrix.shape == labels.shape

    confusion_factor = confusion_factor[~mask].view(confusion_factor.shape[0], -1)


    # select and combine multiple positives
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    pos_confs= confusion_factor[labels.bool()].view(confusion_factor.shape[0], -1)


    # select only the negatives the negatives
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
    neg_confs= confusion_factor[~labels.bool()].view(confusion_factor.shape[0], -1)


    logits = torch.cat([positives, negatives], dim=1)
    log_confs = torch.cat([pos_confs, neg_confs], dim=1)

    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / args.temperature
    return logits, labels, log_confs

def train( projection_head, model, train_loader, test_loader, unlabelled_train_loader, merge_train_loader, args,
           plugin=None):

    optimizer = SGD(list(projection_head.parameters()) + list(model.parameters()), lr=args.lr, momentum=args.momentum,
                    weight_decay=args.weight_decay)

    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 1e-3,
        )

    sup_con_crit = SupConLoss()
    best_epoch_lab, best_epoch_comb, best_epoch = 0, 0, 0
    strategy=args.strategy
    cluster_momentum=args.cluster_momentum

    best_stats = []
    Total_loss=[]
    Contrastive_loss=[]

    accuracy_old=[]
    accuracy_new=[]
    accuracy_all=[]

    old_acc_test, best_test_acc_lab = 0, 0
    unsupervised_smoothing = args.unsupervised_smoothing
    train_report_interval = args.train_report_interval
    test_eval_interval = max(1, int(getattr(args, 'test_eval_interval', 1) or 1))
    save_freq = max(1, int(getattr(args, 'save_freq', 1) or 1))
    prototype_extraction_interval = args.prototype_extraction_interval
    Distance = args.distance
    use_fp16 = bool(getattr(args, 'fp16', False)) and device.type == 'cuda'
    scaler = _make_grad_scaler(enabled=use_fp16)
    print(f'[SPEED] precision={"fp16-AMP (forward fp16, loss fp32)" if use_fp16 else "fp32"} | '
          f'test_eval_interval={test_eval_interval} | save_freq={save_freq}', flush=True)
    best_stats = [float('nan')] * 3
    use_parts = plugin is not None and plugin.use_parts
    if plugin is not None:
        plugin.maybe_estimate_pi(-1, model, args._train_all_test_loader, force=True)
        plugin.init_pseudo(train_loader, model)
    selex_unlab_weight = lambda L, U: L / (U + L)   # SelEx's own sampler weight (kept when pseudo samples are added)

    eb_v2_on = bool(getattr(args, 'enable_eb_v2', False))
    eb_use_hier = eb_v2_on and bool(getattr(args, 'eb_use_hier', True))
    eb_use_fnm = eb_v2_on and bool(getattr(args, 'eb_use_fnm', True))
    if eb_v2_on:
        from prototail.ebward_v2 import apply_selex_fnm
        print(f'[EB-V2] Enabled | mode={args.eb_mode} hier={"ON" if eb_use_hier else "OFF"} '
              f'| fnm={"ON" if eb_use_fnm else "OFF"}', flush=True)

    for epoch in range(args.epochs):
        loss_record = AverageMeter()
        train_acc_record = AverageMeter()

        loss_cons_record = AverageMeter()
        eb_fnm_record = AverageMeter()
        pt_meters = {}

        with torch.no_grad():
            if epoch%prototype_extraction_interval==0:
                uq_index, all_preds, cluster_protos_list, preds_ind_list,  metrics= \
                    extract_labeled_protos(model,  merge_train_loader, args=args, epoch=epoch)
                for i in range(len(preds_ind_list)):
                    preds_ind_list[i] = preds_ind_list[i].to(device).long()
                    cluster_protos_list[i] = cluster_protos_list[i].to(device)
                    if Distance == 'cosine':
                        cluster_protos_list[i]=cluster_protos_list[i]/torch.norm(cluster_protos_list[i],dim=1).unsqueeze(1)
                if plugin is not None:   # ProtoTail: stable novel ids + class-indexed global evidence
                    plugin.on_prototypes(epoch, preds_ind_list, cluster_protos_list,
                                         getattr(args, '_merge_mask_lab', None), getattr(args, '_merge_targets', None))

                cluster_distances_list=[]
                cluster_radius_list=[]
                for i in range(len(preds_ind_list)):
                    if Distance=='euclidean':
                        cluster_distances = torch.cdist(cluster_protos_list[i], cluster_protos_list[i])
                    else:
                        cluster_distances = torch.matmul(cluster_protos_list[i], cluster_protos_list[i].T)

                    cluster_distances_list.append(cluster_distances.clone())
                    cluster_radius = \
                    (cluster_distances + torch.eye(cluster_distances.shape[0]).to(device) * cluster_distances.max()).min(dim=1)[0] / 2
                    cluster_radius_list.append(cluster_radius.clone())



        projection_head.train()
        model.train()

        for batch_idx, batch in enumerate(tqdm(train_loader)):

            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]

            class_labels, mask_lab = class_labels.to(device), mask_lab.to(device).bool()
            images = torch.cat(images, dim=0).to(device)

            # Extract features + projection head (safe AMP: backbone+proj in fp16, all losses in fp32)
            with _autocast(use_fp16):
                if use_parts:
                    features, patch_tokens = plugin.features(model, images)   # same CLS as model(images)
                    cls_feats = features
                else:
                    features = model(images)
                    cls_feats = features
                proj_features = projection_head(features)

            # Upcast to fp32 before 65536-dim cdist, confusion_factor, SupConLoss, and ProtoTail losses
            cls_feats = cls_feats.float()
            if use_parts:
                patch_tokens = patch_tokens.float()
            pos_in_merge = uq_positions(uq_index, uq_idxs)   # was np.argsort(uq_index)[uq_idxs]: wrong for non-dense ids

            features_1, features_2 = cls_feats.detach().chunk(2)
            all_features = torch.cat([features_1, features_2], dim=0)
            # L2-normalize projected features in fp32
            features = torch.nn.functional.normalize(proj_features.float(), dim=-1)
            with torch.no_grad():

                confusion_factor=0
                if Distance == 'euclidean':
                    pair_dist = torch.cdist(all_features, all_features)
                else:
                    normalized_feats = all_features/torch.norm(all_features.unsqueeze(1))
                    pair_dist = torch.matmul(normalized_feats, normalized_feats.T)

                n_labeled = args.num_labeled_classes
                n_unlabeled = args.num_unlabeled_classes

                for i in range(min(len(preds_ind_list), 1 + epoch // 10)):   # level i enters the loss at epoch 10*i
                    cluster_labels=(preds_ind_list[i][pos_in_merge]).clone()
                    cluster_indexer = F.one_hot(cluster_labels.long(), n_labeled +n_unlabeled ).float().T
                    n_labeled = max(int(n_labeled / 2), 1)
                    n_unlabeled = max(int(n_unlabeled / 2), 1)

                    cluster_indexer = torch.cat([cluster_indexer,cluster_indexer],dim=1)
                    n_samples = torch.sum(cluster_indexer, dim=1).unsqueeze(1)
                    n_samples[n_samples == 0] = 1

                    if Distance=='euclidean':
                        distance = torch.cdist(all_features, cluster_protos_list[i].float())
                    else:
                        normalized_feats = all_features / torch.norm(all_features.unsqueeze(1))
                        distance = torch.matmul(normalized_feats, cluster_protos_list[i].float().T)

                    cluster_radius_list[i]= (cluster_indexer*distance.T).sum(dim=1)/n_samples.squeeze()\
                                            *(1-cluster_momentum)+cluster_radius_list[i]* cluster_momentum

                    cluster_labels = torch.cat([cluster_labels,cluster_labels])
                    if Distance=='euclidean':
                        if strategy=='zero_one':
                            confusion_factor+=(pair_dist>2*cluster_radius_list[i][cluster_labels]).float()/2 ** i
                        elif strategy=='pair_dist':
                            confusion_factor += pair_dist / 2 ** i
                        elif strategy=='pair_cluster':
                            confusion_factor += distance[:,cluster_labels] / 2 ** i
                        else:
                            pass

                    else:
                        if strategy=='zero_one':
                            confusion_factor += (pair_dist< distance[:,cluster_labels]/2).float()/ 2 ** i
                        elif strategy == 'pair_dist':
                            confusion_factor += -pair_dist / 2 ** i
                        elif strategy=='pair_cluster':
                            confusion_factor += -distance[:,cluster_labels] / 2 ** i

            # Choose which instances to run the contrastive loss on
            if args.contrast_unlabel_only:
                # Contrastive loss only on unlabelled instances
                f1, f2 = [f[~mask_lab] for f in features.chunk(2)]
                con_feats = torch.cat([f1, f2], dim=0)
            else:
                # Contrastive loss for all examples
                con_feats = features
            confusion_factor = (confusion_factor - confusion_factor.min()) / (
                        confusion_factor.max() - confusion_factor.min() + 0.0000001)
            confusion_factor = confusion_factor / confusion_factor.sum(dim=1).clamp_min(1e-12)   # an all-zero row (NaN radii after an empty cluster) gave 0/0
            contrastive_logits, contrastive_labels, similarity= info_nce_logits(features=con_feats, confusion_factor=confusion_factor, args=args)
            if eb_use_fnm:
                l0_batch_cid = preds_ind_list[0][pos_in_merge]
                if args.contrast_unlabel_only:
                    contrastive_logits, similarity, fnm_frac = apply_selex_fnm(
                        contrastive_logits, similarity,
                        cluster_ids=l0_batch_cid[~mask_lab],
                        n_views=args.n_views,
                    )
                else:
                    contrastive_logits, similarity, fnm_frac = apply_selex_fnm(
                        contrastive_logits, similarity,
                        cluster_ids=l0_batch_cid,
                        labeled_mask=mask_lab,
                        known_targets=class_labels,
                        n_views=args.n_views,
                    )
                eb_fnm_record.update(fnm_frac)
            contrastive_loss = LabelSmoothingLoss()(contrastive_logits, contrastive_labels, similarity, unsupervised_smoothing)

            f1n, f2n = features.chunk(2)
            semisup_con_feats = torch.cat([f1n.unsqueeze(1), f2n.unsqueeze(1)], dim=1)
            # Supervised contrastive loss
            f1, f2 = [f[mask_lab] for f in features.chunk(2)]
            sup_con_feats = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
            sup_con_labels = class_labels[mask_lab]
            sup_con_loss = sup_con_crit(sup_con_feats, labels=sup_con_labels)
            dimension=semisup_con_feats.shape[-1]
            for i in range(min(len(preds_ind_list), 1 + epoch // 10)):   # level i enters the loss at epoch 10*i
                sup_con_loss += sup_con_crit(semisup_con_feats[:, :, :int(dimension/2**(i+1))],
                                             labels=preds_ind_list[i][pos_in_merge]) / 2**(i+1)

            # Total loss
            loss_in = (1 - args.sup_con_weight) * (contrastive_loss) + \
                      args.sup_con_weight * (sup_con_loss)/2

            # Train acc
            _, pred = contrastive_logits.max(1)
            acc = (pred == contrastive_labels).float().mean().item()
            train_acc_record.update(acc, pred.size(0))

            loss_cons_record.update(loss_in.item(), class_labels.size(0))
            loss = loss_in
            if use_parts:   # ProtoTail auxiliary fused CE (+ gate binarization, + tail-aware capacity)
                pt_loss, pt_logs = plugin.aux_loss(cls_feats, patch_tokens, class_labels, mask_lab)
                loss = loss + pt_loss
                for k_, v_ in pt_logs.items():
                    pt_meters.setdefault(k_, AverageMeter()).update(v_, class_labels.size(0))
            if plugin is not None and plugin.xce_on:   # dose control: labelled CE on global evidence only
                x_loss, x_logs = plugin.xce_loss(cls_feats, class_labels, mask_lab)
                loss = loss + x_loss
                for k_, v_ in x_logs.items():
                    pt_meters.setdefault(k_, AverageMeter()).update(v_, class_labels.size(0))
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad(set_to_none=True)
            if plugin is not None:
                plugin.zero_grad()
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                if plugin is not None:
                    plugin.step(scaler=scaler)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
                if plugin is not None:
                    plugin.step()
            if plugin is not None:
                plugin.ema(epoch, class_labels, mask_lab)

        print('Epoch: {} Avg Loss: {:.3f} | Constrastive: {:.3f} '.format(epoch, loss_record.avg, loss_cons_record.avg)
              + ''.join(f'| {k_} {m_.avg:.3f} ' for k_, m_ in pt_meters.items()), flush=True)

        Total_loss.append(loss_record.avg)
        Contrastive_loss.append(loss_cons_record.avg)

        ran_test = False
        with torch.no_grad():
            if (epoch + 1) % train_report_interval == 0:
                print('Testing on unlabelled examples in the training data...')
                all_acc, old_acc, new_acc = test_kmeans(model, unlabelled_train_loader, epoch=epoch, save_name='Train ACC Unlabelled', args=args)
            else:
                all_acc, old_acc, new_acc = metrics["all_acc"], metrics["old_acc"], metrics["new_acc"]
            if (epoch + 1) % test_eval_interval == 0 or (epoch + 1) % train_report_interval == 0 or epoch == args.epochs - 1:
                print('Testing on disjoint test set...')
                all_acc_test, old_acc_test, new_acc_test = test_kmeans(model, test_loader, epoch=epoch, save_name='Test ACC', args=args)
                ran_test = True

            accuracy_old.append(old_acc)
            accuracy_new.append(new_acc)
            accuracy_all.append(all_acc)


        # ----------------
        # LOG
        # ----------------
        args.writer.add_scalar('Loss', loss_record.avg, epoch)
        args.writer.add_scalar('Train Acc Labelled Data', train_acc_record.avg, epoch)
        args.writer.add_scalar('LR', get_mean_lr(optimizer), epoch)

        if (epoch + 1) % train_report_interval == 0:
            print('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))
            print('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test, new_acc_test))
        elif ran_test:
            print('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test, new_acc_test))


        # Step schedule
        exp_lr_scheduler.step()

        if (epoch + 1) % save_freq == 0 or epoch == args.epochs - 1:
            torch.save(model.state_dict(), args.model_path)
            print("model saved to {}.".format(args.model_path))
            torch.save(projection_head.state_dict(), args.model_path[:-3] + '_proj_head.pt')

        # selex-prototail-v1: SelEx picked "best" by Old accuracy on the disjoint TEST set. That is model
        # selection on test labels -> kept only as a labelled ORACLE line; reported numbers = last epoch.
        if ran_test and old_acc_test > best_test_acc_lab:
            best_stats = [all_acc, old_acc, new_acc]
            best_test_acc_lab = old_acc_test
            best_epoch = epoch
            print(f'[ORACLE-BEST] test-Old {old_acc_test:.4f} at ep{epoch} (D_U {all_acc:.4f}/{old_acc:.4f}/'
                  f'{new_acc:.4f}) -- selected with TEST labels, DO NOT REPORT')
            if args.save_oracle_best:
                torch.save(model.state_dict(), args.model_path[:-3] + f'_best.pt')
                torch.save(projection_head.state_dict(), args.model_path[:-3] + f'_proj_head_best.pt')

        if plugin is not None:
            plugin.end_epoch(epoch)
            plugin.maybe_estimate_pi(epoch, model, args._train_all_test_loader)
            train_loader = plugin.pseudo_step(epoch, train_loader, unlabelled_train_loader, args._lab_test_loader,
                                              selex_unlab_weight)
            torch.save(plugin.state_dict(), args.model_path[:-3] + '_prototail.pt')



    print('############# Final Reports #############')
    print('[ORACLE-BEST] (test-selected, DO NOT REPORT) D_U All {:.4f} | Old {:.4f} | New {:.4f} at ep{}'.format(
        best_stats[0], best_stats[1], best_stats[2], best_epoch))
    plot_a_loss(np.arange(0,int(args.epochs)),np.array(Total_loss), "Total")
    plot_a_loss(np.arange(0,int(args.epochs)),np.array(Contrastive_loss), "Contrastive")


    plot_acc(np.arange(0,int(args.epochs)),accuracy_old, accuracy_new, accuracy_all, "features")



def plot_a_loss(x, y, name):

    SMALL_SIZE = 14
    MEDIUM_SIZE = 18
    BIGGER_SIZE = 20
    plt.rc('font', size=SMALL_SIZE)  # controls default text sizes
    plt.rc('axes', titlesize=MEDIUM_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    plt.figure(figsize=(10, 10))
    plt.title(name+" Loss")
    plt.grid(color='gray', linestyle='--', linewidth=0.5)
    plt.plot(x, y, 'cornflowerblue',  linewidth=3)
    plt.xlim(0, x.shape[0]-1)
    plt.locator_params(axis='y', nbins=10)
    plt.xlabel("epochs",)
    plt.ylabel(" Loss")
    plt.savefig("Plots/"+name+"_Loss.png")


def plot_acc(x, old, new, all, name):
    SMALL_SIZE = 14
    MEDIUM_SIZE = 18
    BIGGER_SIZE = 20
    plt.rc('font', size=SMALL_SIZE)  # controls default text sizes
    plt.rc('axes', titlesize=MEDIUM_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=MEDIUM_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    plt.figure(figsize=(10, 10))
    plt.title("Accuracy using "+name+" for clustering")
    plt.grid(color='gray', linestyle='--', linewidth=0.5)

    plt.plot(x, old, color= 'cornflowerblue', label='Old', linewidth=3)
    plt.plot(x, new, color='orangered', label='New', linewidth=3)
    plt.plot(x, all, color='limegreen', label='All', linewidth=3)
    plt.xlabel("epochs")
    plt.ylabel("Accuray")
    plt.xlim(0,x.shape[0]-1)
    plt.locator_params(axis='both', nbins=10)
    plt.legend()
    plt.savefig("Plots/Accuracy_"+name+".png")


def to_loader_order(labels, l_mask):
    """fit_mix(u_feats, l_feats, ...) returns labels ordered as [l_feats; u_feats]: put them back in loader order."""
    order = np.concatenate([np.where(l_mask)[0], np.where(~l_mask)[0]])
    out = torch.empty_like(labels)
    out[torch.from_numpy(order).to(labels.device)] = labels
    return out


def extract_labeled_protos(model, train_loader, args, epoch=0):
    model.eval()

    all_feats = []
    targets = np.array([])
    mask = np.array([])
    ids=np.array([])
    mask_cls=np.array([])
    metrics=dict()

    use_fp16 = bool(getattr(args, 'fp16', False))
    for batch_idx, (images, label, uq_idx, mask_lab_) in enumerate(tqdm(train_loader)):

        images = images[0].to(device, non_blocking=True)
        label, mask_lab_ = label.to(device, non_blocking=True), mask_lab_.to(device, non_blocking=True).bool()

        # Pass features through base model and then additional learnable transform (linear layer)
        with _autocast(use_fp16):
            feats = model(images)
        feats = feats.float()
        all_feats.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        ids=np.append(ids,uq_idx.cpu().numpy())
        mask = np.append(mask, mask_lab_.cpu().bool().numpy())
        mask_cls = np.append(mask_cls,np.array([True if x.item() in range(len(args.train_classes))
                                         else False for x in label]))
    mask = mask.astype(bool)
    mask_cls = mask_cls.astype(bool)
    # -----------------------
    # LEVEL-0 CLUSTERING (EB-Hier or SemiSupKMeans)
    # -----------------------
    all_feats = np.concatenate(all_feats)
    l_feats_np = all_feats[mask]  # Get labelled set
    u_feats_np = all_feats[~mask]  # Get unlabelled set
    l_targets_np = targets[mask]  # Get labelled targets
    u_targets_np = targets[~mask]  # Get unlabelled targets
    n_samples = len(targets)

    use_eb_hier = bool(getattr(args, 'enable_eb_v2', False)) and bool(getattr(args, 'eb_use_hier', True))
    if use_eb_hier:
        from prototail.ebward_v2 import preserve_rng, semantic_eb_ward
        t_eb = time.time()
        with preserve_rng():
            eb_res = semantic_eb_ward(
                u_feats_np, l_feats_np, l_targets_np,
                num_classes=args.num_labeled_classes + args.num_unlabeled_classes,
                num_known=args.num_labeled_classes,
                mode=getattr(args, 'eb_mode', 'cap_ward'),
                kappa=float(getattr(args, 'eb_kappa', 1.5)),
                overcluster_ratio=int(getattr(args, 'eb_overcluster_ratio', 2)),
                seed=int(args.seed) + int(epoch),
                n_init_fine=2,
            )
        all_preds_np = np.empty(n_samples, dtype=np.int64)
        all_preds_np[mask] = l_targets_np.astype(np.int64)
        all_preds_np[~mask] = eb_res['sem_u']
        all_preds = torch.from_numpy(all_preds_np).to(device).long()
        mask_cls = mask_cls[~mask]
        preds = eb_res['sem_u']
        all_acc, old_acc, new_acc = log_accs_from_preds(y_true=u_targets_np, y_pred=preds, mask=mask_cls,
                                                        eval_funcs=args.eval_funcs,
                                                        save_name=f'EB-Hier ({getattr(args, "eb_mode", "cap_ward")}) L0 Train ACC Unlabelled',
                                                        print_output=True)
        print(f'[EB-HIER ep{epoch}] D_U L0 All={all_acc:.4f} Old={old_acc:.4f} New={new_acc:.4f} ({time.time() - t_eb:.1f}s)', flush=True)
        metrics["all_acc"], metrics["old_acc"], metrics["new_acc"] = all_acc, old_acc, new_acc
        args._merge_mask_lab, args._merge_targets = mask, targets
        prototype_higher = []
        prototypes = torch.from_numpy(eb_res['macro_centroids']).to(device).float().clone()
    else:
        if args.unbalanced: cluster_size=None
        else: cluster_size=math.ceil(n_samples /(args.num_labeled_classes + args.num_unlabeled_classes))
        kmeanssem = SemiSupKMeans(k=args.num_labeled_classes + args.num_unlabeled_classes, tolerance=1e-4,
                                  max_iterations=10, init='k-means++',
                                  n_init=1, random_state=None, n_jobs=None, pairwise_batch_size=1024,
                                  mode=None, protos=None,cluster_size=cluster_size)

        l_feats, u_feats, l_targets, u_targets = (torch.from_numpy(x).to(device) for
                                                  x in (l_feats_np, u_feats_np, l_targets_np, u_targets_np))

        kmeanssem.fit_mix(u_feats, l_feats, l_targets)
        all_preds = to_loader_order(kmeanssem.labels_, mask)
        mask_cls=mask_cls[~mask]
        preds = all_preds.cpu().numpy()[~mask]
        all_acc, old_acc, new_acc = log_accs_from_preds(y_true=u_targets.cpu().numpy(), y_pred=preds, mask=mask_cls,
                                                        eval_funcs=args.eval_funcs,
                                                        save_name='SS-K-Means Train ACC Unlabelled', print_output=True)
        metrics["all_acc"], metrics["old_acc"], metrics["new_acc"] = all_acc, old_acc, new_acc
        args._merge_mask_lab, args._merge_targets = mask, targets   # selex-prototail-v1: sanity check of known-cluster ids
        prototype_higher = []
        prototypes = kmeanssem.cluster_centers_.to(device).float().clone()
    n_labeled = args.num_labeled_classes
    n_novel = args.num_unlabeled_classes
    # Guard against empty level-0 clusters (long-tail splits): replace NaN centers with the side's
    # mean prototype BEFORE saving level 0, otherwise cdist().max() becomes NaN and wipes out all radii.
    bad0 = ~torch.isfinite(prototypes).all(dim=1)
    if bad0.any():
        for lo, hi in ((0, n_labeled), (n_labeled, n_labeled + n_novel)):
            ok = ~bad0[lo:hi]
            if (~ok).any():
                prototypes[lo:hi][~ok] = prototypes[lo:hi][ok].mean(0) if ok.any() else 0.
    prototype_higher.append(prototypes.clone())
    label_proto = prototypes.cpu().numpy()[:args.num_labeled_classes, :]
    preds_higher = []

    preds_higher.append(all_preds.clone())
    print('Hierarchy clustering')
    mask_known = (all_preds < args.num_labeled_classes).cpu().numpy()
    l_feats = all_feats[mask_known]  # Get labelled set
    u_feats = all_feats[~mask_known]
    l_feats, u_feats = (torch.from_numpy(x).to(device) for x in (l_feats, u_feats))

    # Coarse levels (joint, non-nested): level i groups ALL level-0 prototypes, known and novel together, by k-means into
    # n_labeled + n_novel groups (100/50/24/12/6/2 on CUB); every image takes the group of its level-0 cluster. Prototypes = mean
    # of the member features (mean of the grouped level-0 prototypes for an empty group). No size re-balancing above level 0.
    feats_t = torch.from_numpy(all_feats).to(device).float()
    prev_labels, prev_protos = all_preds.to(device).long(), prototypes.clone()
    prev_nl, prev_nn = n_labeled, n_novel
    while n_labeled>1:
        n_labeled=max(int(n_labeled/2),1)
        n_novel=max(int(n_novel/2),1)
        parent = torch.from_numpy(KMeans(n_clusters=n_labeled + n_novel, random_state=0).fit(
            prev_protos[:prev_nl + prev_nn].cpu().numpy()).labels_).to(device).long()
        preds_level = parent[prev_labels]
        k = n_labeled + n_novel
        cnt = torch.bincount(preds_level, minlength=k).float()
        sums = torch.zeros(k, feats_t.shape[1], device=device).index_add_(0, preds_level, feats_t)
        child = torch.zeros(k, prev_protos.shape[1], device=device).index_add_(0, parent, prev_protos[:prev_nl + prev_nn])
        child = child / torch.bincount(parent, minlength=k).clamp_min(1)[:, None].float()
        prototypes_level = torch.where(cnt[:, None] > 0, sums / cnt.clamp_min(1)[:, None], child)
        prototype_higher.append(prototypes_level.clone())
        preds_higher.append(preds_level.clone())
        # prev_* stay at level 0, so every level groups the level-0 prototypes directly (levels are not nested)

    return ids,all_preds, prototype_higher,preds_higher, metrics
def test_kmeans(model, test_loader, epoch,
                 save_name, args,projection_head=None, Use_GPU=True):

    model.eval()
    all_feats = []

    targets = np.array([])
    mask = np.array([])

    # First extract all features
    use_fp16 = bool(getattr(args, 'fp16', False))
    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):

        images = images.to(device, non_blocking=True)
        # Pass features through base model and then additional learnable transform (linear layer)
        with _autocast(use_fp16):
            feats = model(images)
        feats = feats.float()
        all_feats.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        mask = np.append(mask, np.array([True if x.item() in range(len(args.train_classes))
                                         else False for x in label]))

    # Get portion of mask_cls which corresponds to the unlabelled set
    mask = mask.astype(bool)
    all_feats = np.concatenate(all_feats)
    # -----------------------
    # EVALUATE
    # -----------------------

    if Use_GPU:
        preds, prototypes = kmeans(X=torch.from_numpy(all_feats).to(device), num_clusters=args.num_unlabeled_classes+args.num_labeled_classes,
                                       distance='euclidean', device=device, tqdm_flag=False, iter_limit=1000)

        preds, prototypes = preds.cpu().numpy(), prototypes.cpu().numpy()
    else:
        kmeanss = KMeans(n_clusters=args.num_labeled_classes + args.num_unlabeled_classes, random_state=0).fit(
            all_feats)
        preds = kmeanss.labels_

    # -----------------------
    # EVALUATE
    # -----------------------
    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask,
                                                    T=epoch, eval_funcs=args.eval_funcs, save_name=save_name,
                                                    writer=args.writer)


    return all_acc, old_acc, new_acc


# ---------------------------------------------------------------------------
# selex-prototail-v1: last-epoch evaluation (the numbers to report)
# ---------------------------------------------------------------------------
class _PrintLogger:
    """SelEx logs with print(); give the ProtoTail modules the same sink."""
    def info(self, msg):
        print(msg, flush=True)

    def warning(self, msg):
        print('WARNING: ' + str(msg), flush=True)


def _seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _extract(model, loader, plugin=None, use_fp16=False):
    model.eval()
    cls_l, cat_l, tgt, mlab = [], [], [], []
    for batch in loader:
        images, label = batch[0], batch[1]
        images = (images[0] if isinstance(images, (list, tuple)) else images).to(device, non_blocking=True)
        with _autocast(use_fp16):
            if plugin is not None and plugin.use_parts:
                cls, patches = plugin.features(model, images)
                cat_l.append(plugin.concat_feature(cls.float(), patches.float()).cpu())
            else:
                cls = model(images)
        cls_l.append(cls.float().cpu())
        tgt.append(np.asarray(label).reshape(-1))
        mlab.append(np.asarray(batch[3]).reshape(-1).astype(bool) if len(batch) > 3
                    else np.zeros(len(label), dtype=bool))
    return (torch.cat(cls_l), torch.cat(cat_l) if cat_l else None,
            np.concatenate(tgt).astype(int), np.concatenate(mlab))


def _ss_kmeans_du(feats, targets, mask_lab, args, seeds, name):
    """SelEx's own final protocol (methods/clustering/k_means.py::test_kmeans_semi_sup):
    SS-K-means on labelled+unlabelled train features, accuracy on the unlabelled part."""
    from methods.clustering.k_means import test_kmeans_semi_sup
    ds = torch.utils.data.TensorDataset(feats, torch.from_numpy(targets), torch.arange(len(targets)),
                                        torch.from_numpy(mask_lab.astype(np.int64)).view(-1, 1))
    loader = DataLoader(ds, batch_size=512, shuffle=False)
    res = []
    for sd in seeds:
        _seed_all(sd)
        a, o, n, _ = test_kmeans_semi_sup(loader, args, K=None, silence=True, unbalanced=args.unbalanced)
        res.append((a, o, n))
    r = np.array(res)
    print(f'[FINAL] {name} SS-K-means D_U ({len(seeds)} seeds): All {r[:, 0].mean():.4f}±{r[:, 0].std():.4f} | '
          f'Old {r[:, 1].mean():.4f}±{r[:, 1].std():.4f} | New {r[:, 2].mean():.4f}±{r[:, 2].std():.4f}', flush=True)
    return r


def _kmeans_test(feats, targets, args, seeds, name):
    """SelEx's per-epoch inductive protocol (test_kmeans): kmeans_pytorch on the disjoint test set."""
    X = torch.nn.functional.normalize(feats, dim=-1).to(device)
    mask = targets < len(args.train_classes)
    res = []
    for sd in seeds:
        _seed_all(sd)
        preds, _ = kmeans(X=X, num_clusters=args.num_labeled_classes + args.num_unlabeled_classes,
                          distance='euclidean', device=device, tqdm_flag=False, iter_limit=1000, seed=sd)
        res.append(log_accs_from_preds(y_true=targets, y_pred=preds.cpu().numpy(), mask=mask,
                                       eval_funcs=args.eval_funcs, save_name=f'FINAL test {name} seed{sd}',
                                       print_output=False))
    r = np.array(res)
    print(f'[FINAL] {name} K-means test ({len(seeds)} seeds): All {r[:, 0].mean():.4f}±{r[:, 0].std():.4f} | '
          f'Old {r[:, 1].mean():.4f}±{r[:, 1].std():.4f} | New {r[:, 2].mean():.4f}±{r[:, 2].std():.4f}', flush=True)
    return r


def final_eval(model, test_loader, args, plugin=None):
    seeds = [int(x) for x in str(args.final_kmeans_seeds).split(',') if x.strip()]
    # SelEx reports the v2 metric ("Train ACC Unlabelled_v2"); log_accs_from_preds returns eval_funcs[0].
    args.eval_funcs = ['v2'] + [f for f in args.eval_funcs if f != 'v2']
    print('=' * 70 + f'\n[FINAL] last epoch {args.epochs - 1}, seeds {seeds}', flush=True)
    use_fp16 = bool(getattr(args, 'fp16', False))
    cls_tr, cat_tr, y_tr, m_tr = _extract(model, args._train_all_test_loader, plugin, use_fp16=use_fp16)
    cls_te, cat_te, y_te, _ = _extract(model, test_loader, plugin, use_fp16=use_fp16)

    # Save L2-normalized CLS features (.npz, float16) for fast offline Pillar-1 (EB-Ward) evaluation
    try:
        tr_norm = F.normalize(cls_tr, dim=-1).numpy().astype(np.float16)
        te_norm = F.normalize(cls_te, dim=-1).numpy().astype(np.float16)
        num_lab = len(args.train_classes)
        np.savez_compressed(
            os.path.join(args.log_dir, 'final_preds_du.npz'),
            cls=tr_norm[~m_tr], targets=y_tr[~m_tr], mask=(y_tr[~m_tr] < num_lab),
            cls_all=tr_norm, targets_all=y_tr, mask_lab=m_tr,
        )
        np.savez_compressed(
            os.path.join(args.log_dir, 'final_preds_test.npz'),
            cls=te_norm, targets=y_te, mask=(y_te < num_lab),
        )
    except Exception as _exc:
        print(f'[FINAL] WARN: failed saving feature .npz: {_exc}', flush=True)

    def block(r):
        return {'all': float(r[:, 0].mean()), 'old': float(r[:, 1].mean()), 'new': float(r[:, 2].mean()),
                'all_std': float(r[:, 0].std()), 'old_std': float(r[:, 1].std()), 'new_std': float(r[:, 2].std()),
                'per_seed_all': [float(x) for x in r[:, 0]]}
    out = {'fix_version': FIX_VERSION, 'epoch': args.epochs - 1, 'seeds': seeds,
           'note': 'last-epoch numbers; du.ss_km_cls = SelEx "Train ACC Unlabelled_v2" protocol',
           'splits': {'du': {'ss_km_cls': block(_ss_kmeans_du(cls_tr, y_tr, m_tr, args, seeds, 'cls'))},
                      'test': {'km_cls': block(_kmeans_test(cls_te, y_te, args, seeds, 'cls'))}}}
    if cat_tr is not None:
        out['splits']['du']['ss_km_concat'] = block(_ss_kmeans_du(cat_tr, y_tr, m_tr, args, seeds, 'concat'))
        out['splits']['test']['km_concat'] = block(_kmeans_test(cat_te, y_te, args, seeds, 'concat'))
    for sp in ('du', 'test'):
        print(f'[FINAL — REPORT] {sp}: ' + ' | '.join(f"{k} {v['all']:.4f}/{v['old']:.4f}/{v['new']:.4f}"
                                                    for k, v in out['splits'][sp].items()), flush=True)
    try:
        from prototail.ebward_v2 import compute_effrank, eval_pillar1_split
        er_du = compute_effrank(cls_tr[~m_tr])
        er_te = compute_effrank(cls_te)
        out['effrank'] = {'du': er_du, 'test': er_te}
        print(f'[FINAL — EFFRANK] du={er_du:.4f} | test={er_te:.4f}', flush=True)
        if bool(getattr(args, 'enable_eb_v2', False)) or bool(getattr(args, 'eb_final_eval', False)):
            p1_seeds = tuple(seeds[:3]) if len(seeds) >= 3 else tuple(seeds)
            xl_np = F.normalize(cls_tr[m_tr], dim=-1).numpy()
            yl_np = y_tr[m_tr]
            out['pillar1'] = {}
            def _p1_eval_fn(yt, yp, mk):
                return log_accs_from_preds(y_true=yt, y_pred=yp, mask=mk, eval_funcs=args.eval_funcs,
                                           save_name='P1', print_output=False)
            for sp, xf, yf in (('du', F.normalize(cls_tr[~m_tr], dim=-1).numpy(), y_tr[~m_tr]),
                               ('test', F.normalize(cls_te, dim=-1).numpy(), y_te)):
                p1 = eval_pillar1_split(
                    xf, yf, xl_np, yl_np,
                    args.num_classes, args.num_labeled_classes,
                    _p1_eval_fn, seeds=p1_seeds,
                )
                out['pillar1'][sp] = p1
                k10 = p1['knn10']
                cw, ew, wd = p1['cap_ward'], p1['eb_ward'], p1['ward']
                print(
                    f'[FINAL — PILLAR1] {sp}: 10NN={k10["all"]:.2f} ({k10["old"]:.2f}/{k10["new"]:.2f}) | '
                    f'CapWard={cw["all"]:.2f}±{cw["all_std"]:.2f} ({cw["old"]:.2f}/{cw["new"]:.2f}, Leak={cw["leak"]:.1f}%) | '
                    f'EBWard={ew["all"]:.2f}±{ew["all_std"]:.2f} ({ew["old"]:.2f}/{ew["new"]:.2f}, Leak={ew["leak"]:.1f}%) | '
                    f'Ward={wd["all"]:.2f}±{wd["all_std"]:.2f} ({wd["old"]:.2f}/{wd["new"]:.2f}, Leak={wd["leak"]:.1f}%)',
                    flush=True,
                )
    except Exception as _exc:
        print(f'[FINAL] WARN: Pillar 1 / EffRank eval failed: {_exc}', flush=True)
    with open(os.path.join(args.log_dir, 'final_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f"[FINAL] written {os.path.join(args.log_dir, 'final_metrics.json')}\n" + '=' * 70, flush=True)
    return out


def build_parser():
    parser = argparse.ArgumentParser(
            description='cluster',
            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v1', 'v2'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    parser.add_argument('--model_name', type=str, default='vit_dino', help='Format is {model_name}_{pretrain}')
    parser.add_argument('--dataset_name', type=str, default='cub', help='options: cifar10, cifar100, scars, aircraft, herbarium_19')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', type=str2bool, default=True)
    parser.add_argument('--imb_ratio', type=int, default=None,
                        help='BaCon long-tail split from data_uq_idxs_bacon (cub: 1/10/20/50, scars: 10)')

    parser.add_argument('--grad_from_block', type=int, default=None, help='default: per dataset, see config.py')
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--save_best_thresh', type=float, default=None)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', default=None, type=int, help='default: per dataset, see config.py')
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--exact_log_dir', type=str2bool, default=False,
                        help='log dir = <exp_root>/metric_learn_gcd/log/<exp_name> (no timestamp, no | characters)')
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--seed', default=1, type=int)

    parser.add_argument('--base_model', type=str, default='vit_dino')
    parser.add_argument('--temperature', type=float, default=None, help='default: per dataset, see config.py')
    parser.add_argument('--sup_con_weight', type=float, default=0.35)
    parser.add_argument('--n_views', default=2, type=int)
    parser.add_argument('--contrast_unlabel_only', type=str2bool, default=False)

    parser.add_argument('--strategy', type=str, default='zero_one')
    parser.add_argument('--cluster_momentum', type=float, default=1)

    parser.add_argument('--unsupervised_smoothing', type=float, default=None, help='default: per dataset, see config.py')
    parser.add_argument('--distance', type=str, default='euclidean',
                        help='options: euclidean, cosine')

    parser.add_argument('--train_report_interval', default=200, type=int)
    parser.add_argument('--test_eval_interval', default=1, type=int,
                        help='Run per-epoch test_kmeans(test_loader) every N epochs (+ last epoch). Zero training impact.')
    parser.add_argument('--save_freq', default=1, type=int,
                        help='Save model + proj_head checkpoints every N epochs (+ last epoch).')
    parser.add_argument('--fp16', type=str2bool, default=False,
                        help='Safe AMP FP16 (backbone+proj in fp16, all losses in fp32).')
    parser.add_argument('--prototype_extraction_interval', default=1, type=int)

    parser.add_argument('--gpu_clustering', type=str2bool, default=True)
    parser.add_argument('--unbalanced', type=str2bool, default=None,
                        help='default: per dataset (config.py); forced True for --imb_ratio unless given')

    parser.add_argument('--gpu_id', default=0, type=int)
    parser.add_argument('--report', type=str2bool, default=False,
                        help='legacy SelEx subprocess report (extract_features + k_means). Balanced SSB only.')

    # selex-prototail-v1: evaluation
    parser.add_argument('--final_kmeans_seeds', type=str, default='0,1,2,3,4')
    parser.add_argument('--max_kmeans_iter', type=int, default=10, help='final SS-K-means (k_means.py default)')
    parser.add_argument('--k_means_init', type=int, default=10, help='final SS-K-means (k_means.py default)')
    parser.add_argument('--save_oracle_best', type=str2bool, default=False,
                        help='also save the test-selected checkpoint (diagnostics only)')

    # ProtoTail part branch
    parser.add_argument('--use_parts', type=str2bool, default=False)
    parser.add_argument('--num_slots', type=int, default=3)
    parser.add_argument('--part_lambda', type=float, default=0.5)
    parser.add_argument('--tau_c', type=float, default=0.1)
    parser.add_argument('--aux_weight', type=float, default=0.5)
    parser.add_argument('--gate_init', type=float, default=-1.0)
    parser.add_argument('--ablate_confidence', type=str2bool, default=False)
    parser.add_argument('--aux_detach_global', type=str2bool, default=False)
    parser.add_argument('--aux_detach_patches', type=str2bool, default=False)
    parser.add_argument('--ablate_adaptive_capacity', type=str2bool, default=False)
    parser.add_argument('--cap_weight', type=float, default=0.05)
    parser.add_argument('--xce_weight', type=float, default=0.0,
                        help='dose control WITHOUT parts: labelled CE on cos(CLS, level-0 prototypes)/tau_c')
    parser.add_argument('--est_kmeans_n_init', type=int, default=10)
    # schedule (None = same fraction of training as the 200-epoch recipe, see prototail/selex_bridge.py)
    parser.add_argument('--proto_ema_start', type=int, default=None)
    parser.add_argument('--novel_ema_end', type=int, default=None)
    parser.add_argument('--est_freq', type=int, default=None)
    # pseudo labelling
    parser.add_argument('--enable_pseudo_labeling', type=str2bool, default=False)
    parser.add_argument('--pseudo_mode', type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument('--confidence_threshold', type=float, default=0.9)
    parser.add_argument('--pseudo_conf_bar', type=float, default=0.5)
    parser.add_argument('--pseudo_bar_k', type=float, default=2.0)
    parser.add_argument('--pseudo_min_hi', type=int, default=10)
    parser.add_argument('--pseudo_top_ratio', type=float, default=0.8)
    parser.add_argument('--max_samples_per_class', type=int, default=500)
    parser.add_argument('--pseudo_update_freq', type=int, default=None)
    parser.add_argument('--max_pseudo_iterations', type=int, default=20)
    parser.add_argument('--pseudo_warmup_epoch', type=int, default=None)
    parser.add_argument('--enable_novel_pseudo', type=str2bool, default=False)
    parser.add_argument('--novel_warmup_epoch', type=int, default=None)
    parser.add_argument('--novel_update_freq', type=int, default=None)
    parser.add_argument('--max_novel_iterations', type=int, default=2)
    parser.add_argument('--novel_max_samples', type=int, default=100)
    parser.add_argument('--novel_jaccard_th', type=float, default=0.6)
    parser.add_argument('--novel_agree_th', type=float, default=0.7)
    parser.add_argument('--novel_min_size', type=int, default=10)

    # Pillar 2 v2 (EB-Ward / Cap-Ward): EB-Hier L0 replacement + Projection-Space EB-FNM
    parser.add_argument('--enable_eb_v2', type=str2bool, default=False)
    parser.add_argument('--eb_use_hier', type=str2bool, default=True)
    parser.add_argument('--eb_use_fnm', type=str2bool, default=True)
    parser.add_argument('--eb_mode', type=str, default='cap_ward', choices=['cap_ward', 'eb_ward', 'ward'])
    parser.add_argument('--eb_kappa', type=float, default=1.5)
    parser.add_argument('--eb_overcluster_ratio', type=int, default=2)
    parser.add_argument('--eb_final_eval', type=str2bool, default=False)
    return parser


def build_backbone(args):
    if dino_v1:
        pretrain_path = dino_pretrain_path
    else:
        pretrain_path = dino_pretrain_path2
    model = vits.__dict__['vit_base']()
    state_dict = torch.load(pretrain_path, map_location='cpu')   # official DINO / DINOv2-reg4 backbone
    model.load_state_dict(state_dict)
    print(f'[{FIX_VERSION}] backbone: {"DINO ViT-B/16" if dino_v1 else "DINOv2 ViT-B/14 reg4"} from {pretrain_path}')
    return model


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    for k, v in dataset_configs[args.dataset_name].items():   # per-dataset settings (config.py) unless given on the command line
        if getattr(args, k) is None:
            if k == 'unbalanced' and args.imb_ratio is not None:
                v = True   # long-tailed split: SelEx's balanced cluster-size constraint does not apply (as for Herbarium-19)
            setattr(args, k, v)
    if (args.aux_detach_global or args.aux_detach_patches) and not args.use_parts:
        parser.error('--aux_detach_* need --use_parts True')
    if args.xce_weight > 0 and args.use_parts:
        parser.error('--xce_weight is the no-parts dose control; do not combine with --use_parts')
    if args.report and args.imb_ratio is not None:
        parser.error('--report runs the legacy scripts that know only SSB splits; final_metrics.json covers imb runs')
    args = get_class_splits(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.num_classes = args.num_labeled_classes + args.num_unlabeled_classes

    init_experiment(args, runner_name=['metric_learn_gcd'],
                    exp_id=(args.exp_name if (args.exact_log_dir and args.exp_name) else None))
    args.logger = _PrintLogger()   # the shared ProtoTail pseudo-label code logs through args.logger
    print(f'Using evaluation function {args.eval_funcs[0]} to print results')
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or 'n/a'
    except Exception:
        commit = 'n/a'
    print(f'[{FIX_VERSION}] commit={commit} device={device} torch={torch.__version__} '
          f'imb_ratio={args.imb_ratio} unbalanced={args.unbalanced} use_parts={args.use_parts} '
          f'pseudo={args.enable_pseudo_labeling}', flush=True)

    # ----------------------
    # BASE MODEL
    # ----------------------
    if args.base_model == 'vit_dino':

        args.interpolation = 3
        args.crop_pct = 0.875
        model = build_backbone(args)

        if args.warmup_model_dir is not None:
            print(f'Loading weights from {args.warmup_model_dir}')
            model.load_state_dict(torch.load(args.warmup_model_dir+'model_best.pt', map_location='cpu'), strict=False)
        model.to(device)

        # NOTE: Hardcoded image size as we do not finetune the entire ViT model
        args.image_size = 224
        args.feat_dim = int(getattr(model, 'embed_dim', 768))   # 768 for ViT-B (DINO / DINOv2)
        args.num_mlp_layers = 3
        args.mlp_out_dim = 65536

        # ----------------------
        # HOW MUCH OF BASE MODEL TO FINETUNE
        # ----------------------
        for m in model.parameters():
            m.requires_grad = False

        # Only finetune layers from block 'args.grad_from_block' onwards
        max_block=0
        for name, m in model.named_parameters():
            if 'block' in name:
                block_num = int(name.split('.')[1])
                if block_num>max_block:
                    max_block=block_num

                if block_num >= args.grad_from_block:
                    m.requires_grad = True

    else:
        raise NotImplementedError
    # --------------------
    # CONTRASTIVE TRANSFORM
    # --------------------
    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)

    # --------------------
    # DATASETS
    # --------------------
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(args.dataset_name,
                                                                                         train_transform,
                                                                                         test_transform,
                                                                                         args)
    from copy import deepcopy
    from data.data_utils import MergedDataset
    labelled_test = deepcopy(datasets['train_labelled'])
    labelled_test.transform = test_transform
    train_all_test = MergedDataset(labelled_dataset=deepcopy(labelled_test),
                                   unlabelled_dataset=deepcopy(unlabelled_train_examples_test))

    # --------------------
    # SAMPLER
    # Sampler which balances labelled and unlabelled examples in each batch
    # --------------------
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sample_weights = [1 if i < label_len else label_len / (unlabelled_len+label_len) for i in range(len(train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset))
    print(f'[DATA] {args.dataset_name} imb_ratio={args.imb_ratio} | labelled={label_len} unlabelled={unlabelled_len} '
          f'test={len(test_dataset)} | known={args.num_labeled_classes} novel={args.num_unlabeled_classes}', flush=True)

    # --------------------
    # DATALOADERS
    # --------------------
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    pin = device.type == 'cuda'
    merge_train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
                                    shuffle=False, pin_memory=pin)

    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False,
                              sampler=sampler, drop_last=True, pin_memory=pin)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers,
                                      batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    args._lab_test_loader = DataLoader(labelled_test, num_workers=args.num_workers, batch_size=args.batch_size,
                                       shuffle=False, pin_memory=pin)
    args._train_all_test_loader = DataLoader(train_all_test, num_workers=args.num_workers,
                                             batch_size=args.batch_size, shuffle=False, pin_memory=pin)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    projection_head = vits.__dict__['DINOHead'](in_dim=args.feat_dim,
                               out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    if args.warmup_model_dir is not None:
        print(f'Loading projection head weights from {args.warmup_model_dir}')
        projection_head.load_state_dict(torch.load(args.warmup_model_dir + 'model_proj_head_best.pt', map_location='cpu'), strict=False)

    projection_head.to(device)

    plugin = None
    if args.use_parts or args.enable_pseudo_labeling or args.xce_weight > 0:
        from prototail.selex_plugin import SelexProtoTail
        plugin = SelexProtoTail(args, args.feat_dim, device, log=lambda m: print(m, flush=True))

    eff = {k: v for k, v in vars(args).items()
           if not k.startswith('_') and isinstance(v, (int, float, str, bool, list, type(None)))}
    eff['train_classes'] = [int(c) for c in args.train_classes]
    eff['unlabeled_classes'] = [int(c) for c in args.unlabeled_classes]
    with open(os.path.join(args.log_dir, 'effective_config.json'), 'w', encoding='utf-8') as f:
        json.dump(eff, f, indent=2, default=str)

    # ----------------------
    # TRAIN
    # ----------------------
    if not os.path.exists('Plots'):
        os.mkdir('Plots')
    train(projection_head, model, train_loader, test_loader_labelled, test_loader_unlabelled, merge_train_loader, args,
          plugin=plugin)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    final_eval(model, test_loader_labelled, args, plugin=plugin)
    if args.report:
        # Legacy SelEx report (balanced SSB splits only): last checkpoint, plus best only if it was saved
        clustering_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'clustering')
        feature_dir = os.path.join(args.log_dir, 'features')
        for name, use_best in (('best', 1), ('last', 0)):
            if use_best and not args.save_oracle_best:
                continue
            print(f"Reports for the {name} checkpoint:", flush=True)
            subprocess.run([sys.executable, os.path.join(clustering_dir, 'extract_features.py'), '--dataset', args.dataset_name,
                            '--warmup_model_dir', args.model_path, '--use_best_model', str(use_best),
                            '--root_dir', feature_dir], check=True)
            subprocess.run([sys.executable, os.path.join(clustering_dir, 'k_means.py'), '--dataset_name', args.dataset_name,
                            '--unbalanced', str(args.unbalanced), '--root_dir', feature_dir,
                            '--prop_train_labels', str(args.prop_train_labels), '--use_ssb_splits', str(args.use_ssb_splits),
                            '--eval_funcs', *args.eval_funcs], check=True)

    print(args.model_path)


if __name__ == "__main__":
    main()
