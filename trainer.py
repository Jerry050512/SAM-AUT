import logging
import os
import torch
import monai
from tqdm import tqdm
import numpy as np

# A simple dice score implementation
def dice_score(preds, targets, smooth=1e-6):
    preds = (preds > 0.5).float()
    targets = (targets > 0.5).float()
    
    intersect = (preds * targets).sum()
    union = preds.sum() + targets.sum()
    
    dice = (2. * intersect + smooth) / (union + smooth)
    return dice.mean()

class SAMTrainer:
    def __init__(self, args, model, train_loader, val_loader, device):
        self.args = args
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # For this task, we will only finetune the mask decoder.
        self.optimizer = torch.optim.Adam(
            self.model.mask_decoder.parameters(),
            lr=args.base_lr,
            weight_decay=args.weight_decay
        )
        self.loss_fn = monai.losses.DiceCELoss(sigmoid=True, squared_pred=True, reduction='mean')

        self.epochs_run = 0

    def _run_epoch(self, epoch):
        self.model.train()
        # Only the mask decoder should be in training mode.
        self.model.image_encoder.eval()
        self.model.prompt_encoder.eval()

        epoch_loss = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.args.max_epochs} [Training]")
        for batch in pbar:
            self.optimizer.zero_grad()
            
            images = batch['image'].to(self.device)
            gts = batch['gt'].to(self.device)

            with torch.no_grad():
                image_embeddings = self.model.image_encoder(images)

            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
            )

            low_res_masks, _ = self.model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )

            gts_resized = torch.nn.functional.interpolate(
                gts,
                size=(low_res_masks.shape[-2], low_res_masks.shape[-1]),
                mode='bilinear',
                align_corners=False
            )

            loss = self.loss_fn(low_res_masks, gts_resized)

            loss.backward()
            self.optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_epoch_loss = epoch_loss / len(self.train_loader)
        logging.info(f"Epoch {epoch+1} Train Loss: {avg_epoch_loss:.4f}")

    def _validate(self, epoch):
        self.model.eval()
        val_loss = 0
        val_dice = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.args.max_epochs} [Validation]")
        with torch.no_grad():
            for batch in pbar:
                images = batch['image'].to(self.device)
                gts = batch['gt'].to(self.device)

                image_embeddings = self.model.image_encoder(images)
                
                sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                    points=None,
                    boxes=None,
                    masks=None,
                )

                low_res_masks, _ = self.model.mask_decoder(
                    image_embeddings=image_embeddings,
                    image_pe=self.model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                )

                gts_resized = torch.nn.functional.interpolate(
                    gts,
                    size=(low_res_masks.shape[-2], low_res_masks.shape[-1]),
                    mode='bilinear',
                    align_corners=False
                )

                loss = self.loss_fn(low_res_masks, gts_resized)
                dice = dice_score(torch.sigmoid(low_res_masks), gts_resized)

                val_loss += loss.item()
                val_dice += dice.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{dice.item():.4f}")

        avg_val_loss = val_loss / len(self.val_loader)
        avg_val_dice = val_dice / len(self.val_loader)

        logging.info(f"Epoch {epoch+1} Validation Loss: {avg_val_loss:.4f}, Validation Dice: {avg_val_dice:.4f}")
        return avg_val_loss

    def _save_checkpoint(self, epoch):
        checkpoint_dir = os.path.dirname(self.args.checkpoint_path)
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        torch.save(self.model.state_dict(), self.args.checkpoint_path)
        logging.info(f"Checkpoint saved to {self.args.checkpoint_path} at epoch {epoch+1}")

    def train(self):
        logging.info("Starting training process...")
        
        for epoch in range(self.epochs_run, self.args.max_epochs):
            self._run_epoch(epoch)
            
            if (epoch + 1) % self.args.val_epoch_duration == 0:
                self._validate(epoch)
                self._save_checkpoint(epoch)

        # Final save
        self._save_checkpoint(self.args.max_epochs -1)
        logging.info("Training complete.")