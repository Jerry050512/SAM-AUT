import argparse
import logging
import os
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
from segment_anything import sam_model_registry
from dataset.NEUDataset import NEUDataset, ResizeAndPad
from trainer import SAMTrainer
from utils import set_seed
from PIL import Image
import numpy as np

def main(args):
    # Setup logging
    log_dir = os.path.dirname(args.log_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logging.basicConfig(filename=args.log_path, level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logging.getLogger().addHandler(console_handler)

    set_seed(42)

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # The model is loaded differently depending on whether we are training or testing.
    # This will be handled inside the 'if args.train' and 'if args.test' blocks.
    sam_model = None

    # Setup datasets
    transform = Compose([ResizeAndPad(output_size=1024)])
    
    # --- Training ---
    if args.train:
        logging.info("Starting training...")
        logging.info("Loading model for training...")
        sam_model = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
        sam_model.to(device)

        train_dataset = NEUDataset(root_dir=args.dataset_path, split='train', transform=transform)
        train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=1)

        val_dataset = NEUDataset(root_dir=args.dataset_path, split='train', transform=transform)
        val_dataloader = DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=1)

        trainer = SAMTrainer(
            args=args,
            model=sam_model,
            train_loader=train_dataloader,
            val_loader=val_dataloader,
            device=device
        )
        trainer.train()
        logging.info("Training finished.")

    # --- Testing ---
    if args.test:
        logging.info("Starting testing...")

        # If we didn't train in this run, we need to load the model from the checkpoint file.
        # The `sam_model` object from the training step is used if training was enabled.
        if not args.train:
            logging.info("Loading model for testing...")
            # Instantiate a fresh model. The 4-channel adaptation is handled by the registry.
            sam_model = sam_model_registry[args.model_type](checkpoint=None)
            if os.path.exists(args.checkpoint_path):
                sam_model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
                logging.info(f"Loaded checkpoint from {args.checkpoint_path}")
            else:
                logging.error(f"Testing requires a checkpoint at {args.checkpoint_path}, but it was not found.")
                return
            sam_model.to(device)

        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir)

        test_dataset = NEUDataset(root_dir=args.dataset_path, split='test', transform=transform)
        test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)

        sam_model.eval()
        with torch.no_grad():
            for batch in test_dataloader:
                image = batch['image'].to(device)
                name = batch['name'][0]
                original_size = batch['original_size']
                original_size = (original_size[1].item(), original_size[0].item()) # H, W

                # 1. Pre-calculate image embedding
                image_embedding = sam_model.image_encoder(image)
                
                # 2. Generate a grid of points for prompting
                points_per_side = 16
                point_coords = np.linspace(0, 1023, points_per_side, dtype=int)
                grid_points = np.stack(np.meshgrid(point_coords, point_coords), axis=-1).reshape(-1, 2)
                point_labels = np.ones(grid_points.shape[0], dtype=int)

                # 3. Run inference with grid prompts
                points_torch = torch.as_tensor(grid_points, dtype=torch.float, device=device).unsqueeze(0)
                labels_torch = torch.as_tensor(point_labels, dtype=torch.int, device=device).unsqueeze(0)

                sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
                    points=(points_torch, labels_torch),
                    boxes=None,
                    masks=None,
                )

                low_res_masks, _ = sam_model.mask_decoder(
                    image_embeddings=image_embedding,
                    image_pe=sam_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=True, # Get multiple masks for disambiguation
                )

                # 4. Combine masks by taking the union of all predicted masks
                final_low_res_mask = torch.any(low_res_masks, dim=1, keepdim=True)

                upscaled_mask = sam_model.postprocess_masks(
                    final_low_res_mask,
                    input_size=image.shape[-2:],
                    original_size=original_size,
                ).squeeze()

                # 5. Convert to binary mask and save
                final_mask_np = (upscaled_mask > sam_model.mask_threshold).cpu().numpy().astype(np.uint8) * 255

                mask_image = Image.fromarray(final_mask_np)

                output_path = os.path.join(args.output_dir, name.replace('.bmp', '.png'))
                mask_image.save(output_path)
                logging.info(f"Saved prediction for {name} to {output_path}")

        logging.info("Testing finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default='../datasets/NEU-RSDDS-AUG', help='path to dataset')
    parser.add_argument('--model_type', type=str, default='vit_b')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/sam_vit_b_01ec64.pth', help="Path to the SAM pretrained checkpoint.")

    # Paths
    parser.add_argument('--log_path', type=str, default='/hy-tmp/output/result.log')
    parser.add_argument('--checkpoint_path', type=str, default='/hy-tmp/output/checkpoint.pth')
    parser.add_argument('--output_dir', type=str, default='/hy-tmp/output/predictions/')

    # Training args
    parser.add_argument('--train', action='store_true', help="Enable training.")
    parser.add_argument('--max_epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--base_lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--val_epoch_duration', type=int, default=5, help="Save checkpoint every N epochs.")

    # Testing args
    parser.add_argument('--test', action='store_true', help="Enable testing.")

    # Environment
    parser.add_argument('--device', type=str, default='cuda:0', help="Device to use for training and testing.")

    args = parser.parse_args()
    main(args)