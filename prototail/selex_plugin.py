"""ProtoTail plug-in for SelEx (selex-prototail-v1).

One object owns everything ProtoTail adds to SelEx, so contrastive_training.py
only calls a few hooks and runs unchanged when the plug-in is off:

  on_prototypes   after SelEx's per-epoch SS-K-means: align novel ids, refresh
                  the PrototypeHead (class-indexed global evidence)
  aux_loss        auxiliary fused CE on labelled images (+ gate binarization,
                  + tail-aware capacity loss)
  step / ema      part/gate optimizers, prototype EMA (known every epoch >= start,
                  novel only <= novel_ema_end)
  end_epoch       schedulers, pi_hat re-estimation, logs
  pseudo_step     dual-door pseudo-labelling (known door D1 + novel door D2),
                  decisions on test-transform images, ReloadPseudoDataset

Math and defaults are the BaCon / SimGCD-fix ones; only the global evidence
(SelEx has no classifier) and the epoch schedule (SelEx trains 20-50 epochs)
are SelEx-specific, see selex_bridge.py.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import SGD, lr_scheduler

from prototail.part_modules import (LatentPartModule, PartPrototypeBank, compute_gate_reg_loss,
                                    compute_target_capacity, compute_dist_adaptive_gate_loss)
from prototail.selex_bridge import (forward_tokens, align_novel_clusters, PrototypeHead, resolve_schedule)
from prototail import pseudo as P


class SelexProtoTail:
    def __init__(self, args, feat_dim, device, log=print):
        self.args = args
        self.device = device
        self.log = log
        self.use_parts = bool(args.use_parts)
        self.xce_on = (not self.use_parts) and float(getattr(args, 'xce_weight', 0.0)) > 0
        self.use_cap = self.use_parts and not args.ablate_adaptive_capacity
        self.pseudo_on = bool(args.enable_pseudo_labeling)
        self.NL, self.K = args.num_labeled_classes, args.num_labeled_classes + args.num_unlabeled_classes
        self.head = PrototypeHead(self.K, feat_dim, temperature=args.tau_c).to(device)
        self.prev_novel = None
        self.cap_target = None
        self.schedule = resolve_schedule(args)
        log(f'[ProtoTail-SelEx] schedule (epochs, scaled from the 200-epoch recipe): {self.schedule}')
        if self.use_parts:
            self.part_module = LatentPartModule(dim=feat_dim, num_slots=args.num_slots).to(device)
            self.part_bank = PartPrototypeBank(self.K, args.num_slots, feat_dim).to(device)
            torch.nn.init.constant_(self.part_bank.gate_logits, float(args.gate_init))
            self.opt_part = SGD(self.part_module.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
            self.opt_gate = SGD([self.part_bank.gate_logits], lr=0.01, momentum=0.9)
            self.sch_part = lr_scheduler.CosineAnnealingLR(self.opt_part, T_max=args.epochs, eta_min=0.05 * 1e-3)
            self.sch_gate = lr_scheduler.CosineAnnealingLR(self.opt_gate, T_max=args.epochs, eta_min=0.01 * 1e-3)
            log(f'[ProtoTail-SelEx] parts ON: M={args.num_slots}, K={self.K}, aux_weight={args.aux_weight}, '
                f'lambda={args.part_lambda}, detach_global={args.aux_detach_global}, '
                f'detach_patches={args.aux_detach_patches}, tail-aware={"ON" if self.use_cap else "OFF"}')
        # pseudo-labelling state
        self.ce_view = None
        self.pseudo_iteration = 0
        self.used = set()
        self.samples = []
        self._last = None

    # ------------------------------------------------------------------ prototypes
    @torch.no_grad()
    def on_prototypes(self, epoch, preds_ind_list, cluster_protos_list, merge_mask_lab=None, merge_targets=None):
        labels0, protos0 = preds_ind_list[0], cluster_protos_list[0]
        labels0, protos0, self.prev_novel, match = align_novel_clusters(labels0, protos0, self.NL, self.prev_novel)
        preds_ind_list[0], cluster_protos_list[0] = labels0, protos0
        self.head.set_prototypes(protos0)
        msg = f'[ProtoTail-SelEx] ep{epoch}: level-0 prototypes -> head; novel-id alignment cos={match:.3f}'
        if merge_mask_lab is not None and merge_targets is not None:
            lab = np.asarray(merge_mask_lab, dtype=bool)
            ok = (labels0.cpu().numpy()[lab] == np.asarray(merge_targets)[lab].astype(int)).mean()
            msg += f' | labelled imgs in their own class cluster: {100 * ok:.1f}% (must be 100)'
        self.log(msg)

    def maybe_estimate_pi(self, epoch, model, train_all_test_loader, force=False):
        if not self.use_cap:
            return
        if not force and (epoch + 1) % int(self.args.est_freq) != 0:
            return
        from prototail.dist_est import dist_est
        t0 = time.time()
        est = dist_est(model, train_all_test_loader, self.args, self.device).float()
        self.cap_target = compute_target_capacity(est, self.args.num_slots).to(self.device)
        NL, t = self.NL, self.cap_target
        self.log(f'[TAIL-AWARE] after ep{epoch}: pi_hat known min/med/max={est[:NL].min():.0f}/'
                 f'{est[:NL].median():.0f}/{est[:NL].max():.0f} novel min/med/max={est[NL:].min():.0f}/'
                 f'{est[NL:].median():.0f}/{est[NL:].max():.0f} | M_target mean known={t[:NL].mean():.2f} '
                 f'novel={t[NL:].mean():.2f} range=[{t.min():.2f},{t.max():.2f}] ({time.time() - t0:.1f}s)')
        model.train()

    # ------------------------------------------------------------------ training step
    def features(self, model, images):
        """(cls, patches) — cls equals model(images)."""
        return forward_tokens(model, images)

    def aux_loss(self, cls, patches, class_labels, mask_lab):
        a = self.args
        r_norm, _ = self.part_module(patches.detach() if a.aux_detach_patches else patches)
        g_part, _, gates = self.part_bank(r_norm)
        g_glob = self.head.cosine(cls.detach() if a.aux_detach_global else cls)
        fused = g_glob + a.part_lambda * g_part
        sup_logits = torch.cat([f[mask_lab] for f in (fused / a.tau_c).chunk(2)], dim=0)
        sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
        aux = torch.nn.functional.cross_entropy(sup_logits, sup_labels)
        loss_gate, _, _ = compute_gate_reg_loss(gates)
        loss = a.aux_weight * aux + 0.05 * loss_gate
        logs = {'aux': aux.item(), 'gate': loss_gate.item()}
        if self.use_cap and self.cap_target is not None:
            loss_cap = compute_dist_adaptive_gate_loss(gates, self.cap_target)
            loss = loss + a.cap_weight * loss_cap
            logs['cap'] = loss_cap.item()
        B = class_labels.size(0)
        self._last = (r_norm[:B].detach().float(), g_glob[:B].detach().float())
        return loss, logs

    def xce_loss(self, cls, class_labels, mask_lab):
        """Dose control (no parts): the same labelled CE on the global evidence that the fused CE adds,
        cos(CLS, level-0 prototypes)/tau. Tells how much of a ProtoTail change is just extra Known CE."""
        g = self.head.cosine(cls)
        logits = torch.cat([f[mask_lab] for f in (g / self.args.tau_c).chunk(2)], dim=0)
        labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
        ce = torch.nn.functional.cross_entropy(logits, labels)
        return self.args.xce_weight * ce, {'xce': ce.item()}

    def zero_grad(self):
        if self.use_parts:
            self.opt_part.zero_grad(set_to_none=True)
            self.opt_gate.zero_grad(set_to_none=True)

    def step(self, scaler=None):
        if self.use_parts:
            if scaler is not None:
                scaler.step(self.opt_part)
                scaler.step(self.opt_gate)
            else:
                self.opt_part.step()
                self.opt_gate.step()

    @torch.no_grad()
    def ema(self, epoch, class_labels, mask_lab):
        if not self.use_parts or self._last is None or epoch < min(int(self.args.proto_ema_start), self.args.epochs - 1):
            return
        r_v0, g_v0 = self._last
        if mask_lab.sum() > 0:
            self.part_bank.update_ema(r_v0[mask_lab], class_labels[mask_lab])
        if epoch <= int(self.args.novel_ema_end) and (not mask_lab.all()) and not self.args.ablate_confidence:
            nm = ~mask_lab
            pred = g_v0[nm].argmax(dim=-1)
            w = torch.softmax(g_v0[nm] / self.args.tau_c, dim=-1).max(dim=-1)[0]
            self.part_bank.update_ema_novel(r_v0[nm], pred, w)

    def end_epoch(self, epoch):
        if not self.use_parts:
            return
        self.sch_part.step()
        self.sch_gate.step()
        g = self.part_bank.get_gates().detach()
        msg = (f'[AdaPart] ep{epoch} gates: mean={g.mean().item():.3f} frac_open(>0.5)='
               f'{(g > 0.5).float().mean().item():.3f} active_slots_per_class~={g.sum(-1).mean().item():.2f}')
        if self.cap_target is not None:
            gs = g.sum(-1)
            c = np.corrcoef(gs.cpu().numpy(), self.cap_target.cpu().numpy())[0, 1]
            msg += (f' | gate_sum known={gs[:self.NL].mean().item():.2f} novel={gs[self.NL:].mean().item():.2f}'
                    f' corr(gate_sum, M_target)={c:.3f}')
        self.log(msg)

    # ------------------------------------------------------------------ pseudo-labelling
    def init_pseudo(self, train_loader, model):
        if not self.pseudo_on:
            return
        self.ce_view = P.CEView(model, self.head)
        a = self.args
        a.pseudo_events = []
        a.uq2true = P.build_uq_to_true_label(train_loader.dataset.unlabelled_dataset)
        self.orig_counts = {}
        P.count_labeled_per_class(train_loader.dataset.labelled_dataset, self.orig_counts)
        self.cur_counts = dict(self.orig_counts)
        self.added_per_class = {}
        a._novel_iteration, a._novel_dim_members, a._novel_prev_dbi = 0, {}, None
        self.log(f'[PSEUDO LABELING] Enabled - Mode {a.pseudo_mode} | novel door '
                 f'{"ON" if a.enable_novel_pseudo else "OFF"} | head = SelEx level-0 prototypes (cos/{a.tau_c})')

    def pseudo_step(self, epoch, train_loader, unlab_test_loader, lab_test_loader, unlab_weight):
        a = self.args
        if not self.pseudo_on or a.pseudo_update_freq <= 0:
            return train_loader
        warm = int(a.pseudo_warmup_epoch)
        if epoch < warm or (epoch - warm) % int(a.pseudo_update_freq) != 0 \
                or self.pseudo_iteration >= a.max_pseudo_iterations:
            return train_loader
        self.pseudo_iteration += 1
        a.current_epoch = epoch
        a._novel_gate_summary = None
        self.log('=' * 60 + f'\n[PSEUDO LABELING] Iteration {self.pseudo_iteration} (epoch {epoch})')
        target = None
        new, newly = [], set()
        if a.pseudo_mode == 1:
            stats = P.evaluate_train_labeled_per_class_accuracy(self.ce_view, lab_test_loader, self.NL)
            target = max(stats, key=lambda c: stats[c]['acc'])
            ties = sum(1 for c in stats if stats[c]['acc'] == stats[target]['acc'])
            self.log(f"[MODE 1] Best train class: {target} (train-acc: {stats[target]['acc']:.3f}, "
                     f"{ties} classes tied at that acc)")
        elif a.pseudo_mode == 3:
            bar = P._resolve_conf_bar(a)
            target, _, details, cst = P.compute_unsupervised_class_scores(
                self.ce_view, unlab_test_loader, self.NL, conf_bar=bar, min_hi=a.pseudo_min_hi)
            self.log(f"[MODE 3] conf p50={cst['p50']:.3f} p90={cst['p90']:.3f} max={cst['max']:.3f} (bar={bar:.4f})"
                     + ('' if target is None else f" -> class {target} (n_hi {details[target]['n_hi']})"))
        elif a.pseudo_mode == 2:
            self.log(f'[MODE 2] Threshold: {a.confidence_threshold}')
        if a.pseudo_mode != 0 and not (a.pseudo_mode == 3 and target is None):
            new, newly = P.collect_pseudo_labels_from_unlabeled(
                self.ce_view, unlab_test_loader, mode=a.pseudo_mode, target_class=target,
                max_samples=a.max_samples_per_class, threshold=a.confidence_threshold,
                used_uq_idxs=self.used, top_ratio=a.pseudo_top_ratio,
                max_label=self.NL if a.pseudo_mode == 2 else None)
            self.used |= newly
        if a.enable_novel_pseudo:
            nw, nf = int(a.novel_warmup_epoch), int(a.novel_update_freq)
            if epoch >= nw and (epoch - nw) % nf == 0 and a._novel_iteration < a.max_novel_iterations:
                a._novel_iteration += 1
                self.log(f'[NOVEL-PSEUDO] Iteration {a._novel_iteration} (epoch {epoch})')
                nov = P.collect_novel_pseudo_from_unlabeled(self.ce_view, self.ce_view.backbone, unlab_test_loader,
                                                            lab_test_loader, a, used_uq_idxs=self.used)
                self.used |= {s['uq_idx'] for s in nov}
                new = new + nov
        audit = P.audit_pseudo_samples(new, a.uq2true, num_labeled=self.NL)
        P.log_pseudo_audit(audit, self.pseudo_iteration, target, a)
        if new:
            train_loader = P.update_train_loader(train_loader, train_loader.dataset, new, unlab_weight=unlab_weight)
            self.samples.extend({'label': int(s['label']), 'uq_idx': int(s['uq_idx'])} for s in new)
            for s in new:
                self.added_per_class[s['label']] = self.added_per_class.get(s['label'], 0) + 1
            P.count_pseudo_into(self.cur_counts, new)
            P.log_labeled_distribution(self.orig_counts, self.cur_counts, self.added_per_class, a)
            a.pseudo_events.append({'iteration': self.pseudo_iteration, 'epoch': epoch,
                                    'n_selected': len(new), **audit})
            self.log(f'Total pseudo samples added: {len(self.samples)}')
        return train_loader

    # ------------------------------------------------------------------ eval / save
    @torch.no_grad()
    def concat_feature(self, cls, patches):
        """norm([norm(CLS) || norm(gate-weighted slot pool)]) — diagnostic eval feature."""
        r_norm, _ = self.part_module(patches)
        a = self.part_bank.get_gates().mean(dim=0)
        pool = (r_norm * a.view(1, -1, 1)).sum(dim=1)
        return F.normalize(torch.cat([F.normalize(cls.float(), dim=-1), F.normalize(pool.float(), dim=-1)], -1), dim=-1)

    def state_dict(self):
        d = {'head': self.head.state_dict(), 'prev_novel': self.prev_novel, 'pseudo_samples': self.samples}
        if self.use_parts:
            d.update(part_module=self.part_module.state_dict(), part_bank=self.part_bank.state_dict())
        return d
