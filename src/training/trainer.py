import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from ..data.dataset import collate_mol_graphs, collate_triplets
from ..utils.helpers import AverageMeter, ensure_dir
from .losses import CliffAwareLoss


class Trainer:
    def __init__(self, model, optimizer, loss_fn, device, save_dir="checkpoints", model_name="model"):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.save_dir = save_dir
        self.model_name = model_name
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        ensure_dir(save_dir)

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        loss_meter = AverageMeter()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        for batch in pbar:
            loss = self._compute_loss(batch)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            loss_meter.update(loss.item(), len(batch["activity"]))
            pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})
        return loss_meter.avg

    def validate(self, val_loader, epoch):
        self.model.eval()
        loss_meter = AverageMeter()
        all_preds = []
        all_targets = []
        all_cliff_labels = []
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
            for batch in pbar:
                loss = self._compute_loss(batch)
                loss_meter.update(loss.item(), len(batch["activity"]))
                preds = self._predict(batch)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(batch["activity"].cpu().numpy().tolist())
                if "is_cliff" in batch:
                    all_cliff_labels.extend(batch["is_cliff"].cpu().numpy().tolist())
                pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})
        return loss_meter.avg, np.array(all_preds), np.array(all_targets), np.array(all_cliff_labels) if all_cliff_labels else None

    def fit(self, train_loader, val_loader, epochs=200, patience=20, scheduler=None):
        no_improve = 0
        if scheduler is None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
            )
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)
            val_loss, val_preds, val_targets, val_cliff = self.validate(val_loader, epoch)
            self.val_losses.append(val_loss)
            scheduler.step(val_loss)
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, lr={self.optimizer.param_groups[0]['lr']:.6f}")
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                no_improve = 0
                self._save_checkpoint(epoch, val_loss)
            else:
                no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}, best epoch: {self.best_epoch}")
                break
        self._load_best_checkpoint()
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
        }

    def predict(self, data_loader):
        self.model.eval()
        all_preds = []
        all_targets = []
        all_cliff_labels = []
        all_smiles = []
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting"):
                preds = self._predict(batch)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(batch["activity"].cpu().numpy().tolist())
                if "is_cliff" in batch:
                    all_cliff_labels.extend(batch["is_cliff"].cpu().numpy().tolist())
                all_smiles.extend(batch["smiles"])
        result = {
            "predictions": np.array(all_preds),
            "targets": np.array(all_targets),
            "smiles": all_smiles,
            "cliff_labels": np.array(all_cliff_labels) if all_cliff_labels else None,
        }
        return result

    def _compute_loss(self, batch):
        model_cls_name = self.model.__class__.__name__
        if 'CliffAware' in model_cls_name:
            ecfp_input = batch.get("ecfp")
            graph_input = batch.get("graph")
            ecfp_input = ecfp_input.to(self.device) if ecfp_input is not None else None
            graph_input = graph_input.to(self.device) if graph_input is not None else None
            predictions = self.model(ecfp_input, graph_input)
        elif hasattr(self.model, 'network') and not hasattr(self.model, 'convs'):
            predictions = self.model(batch["ecfp"].to(self.device))
        else:
            predictions = self.model(batch["graph"].to(self.device))
        targets = batch["activity"].to(self.device)
        cliff_labels = batch.get("is_cliff", None)
        if cliff_labels is not None:
            cliff_labels = cliff_labels.to(self.device)
        if isinstance(self.loss_fn, CliffAwareLoss):
            loss = self.loss_fn(predictions, targets, cliff_labels)
        else:
            loss = self.loss_fn(predictions, targets)
        return loss

    def _predict(self, batch):
        model_cls_name = self.model.__class__.__name__
        if 'CliffAware' in model_cls_name:
            ecfp_input = batch.get("ecfp")
            graph_input = batch.get("graph")
            ecfp_input = ecfp_input.to(self.device) if ecfp_input is not None else None
            graph_input = graph_input.to(self.device) if graph_input is not None else None
            return self.model(ecfp_input, graph_input)
        elif hasattr(self.model, 'network') and not hasattr(self.model, 'convs'):
            return self.model(batch["ecfp"].to(self.device))
        else:
            return self.model(batch["graph"].to(self.device))

    def _save_checkpoint(self, epoch, val_loss):
        path = os.path.join(self.save_dir, f"{self.model_name}_best.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
        }, path)

    def _load_best_checkpoint(self):
        path = os.path.join(self.save_dir, f"{self.model_name}_best.pt")
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")


class CliffAwareTrainer(Trainer):
    def __init__(self, model, optimizer, loss_fn, device, save_dir="checkpoints", model_name="cliff_aware",
                 triplet_loader=None, triplet_weight=0.5):
        super().__init__(model, optimizer, loss_fn, device, save_dir, model_name)
        self.triplet_loader = triplet_loader
        self.triplet_weight = triplet_weight

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        loss_meter = AverageMeter()
        reg_meter = AverageMeter()
        trip_meter = AverageMeter()
        triplet_iter = iter(self.triplet_loader) if self.triplet_loader else None
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        for batch_idx, batch in enumerate(pbar):
            ecfp = batch.get("ecfp")
            graph = batch.get("graph")
            ecfp = ecfp.to(self.device) if ecfp is not None else None
            graph = graph.to(self.device) if graph is not None else None
            targets = batch["activity"].to(self.device)
            cliff_labels = batch.get("is_cliff", None)
            if cliff_labels is not None:
                cliff_labels = cliff_labels.to(self.device)
            predictions, ecfp_emb, gnn_emb, fused_emb, att_weights = self.model(
                ecfp, graph, return_features=True
            )
            reg_loss = self.loss_fn(predictions, targets, cliff_labels)
            total_loss = reg_loss
            if triplet_iter is not None:
                try:
                    triplet_batch = next(triplet_iter)
                except StopIteration:
                    triplet_iter = iter(self.triplet_loader)
                    triplet_batch = next(triplet_iter)
                anchor_ecfp = triplet_batch["anchor"].get("ecfp")
                anchor_graph = triplet_batch["anchor"].get("graph")
                anchor_ecfp = anchor_ecfp.to(self.device) if anchor_ecfp is not None else None
                anchor_graph = anchor_graph.to(self.device) if anchor_graph is not None else None
                anchor_emb = self.model.get_embedding(anchor_ecfp, anchor_graph)
                pos_ecfp = triplet_batch["positive"].get("ecfp")
                pos_graph = triplet_batch["positive"].get("graph")
                pos_ecfp = pos_ecfp.to(self.device) if pos_ecfp is not None else None
                pos_graph = pos_graph.to(self.device) if pos_graph is not None else None
                positive_emb = self.model.get_embedding(pos_ecfp, pos_graph)
                neg_ecfp = triplet_batch["negative"].get("ecfp")
                neg_graph = triplet_batch["negative"].get("graph")
                neg_ecfp = neg_ecfp.to(self.device) if neg_ecfp is not None else None
                neg_graph = neg_graph.to(self.device) if neg_graph is not None else None
                negative_emb = self.model.get_embedding(neg_ecfp, neg_graph)
                triplet_loss = F.triplet_margin_loss(
                    anchor_emb, positive_emb, negative_emb, margin=1.0
                )
                total_loss = total_loss + self.triplet_weight * triplet_loss
                trip_meter.update(triplet_loss.item(), 1)
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            loss_meter.update(total_loss.item(), len(targets))
            reg_meter.update(reg_loss.item(), len(targets))
            pbar.set_postfix({
                "loss": f"{loss_meter.avg:.4f}",
                "reg": f"{reg_meter.avg:.4f}",
                "trip": f"{trip_meter.avg:.4f}" if trip_meter.count > 0 else "N/A",
            })
        return loss_meter.avg
