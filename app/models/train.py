import os
import cv2
import numpy as np
from app.utils.logger import logger
from app.utils.generator import RoadGenerator
from app.models.lane_seg_model import HAS_TORCH, LaneSegUNet

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader

    class SyntheticLaneDataset(Dataset):
        def __init__(self, num_samples=60, width=512, height=256):
            self.num_samples = num_samples
            self.width = width
            self.height = height
            self.generator = RoadGenerator(width=width, height=height)
            
            # Pre-generate samples in memory to speed up training
            self.images = []
            self.masks = []
            
            logger.info(f"Pre-generating {num_samples} synthetic training samples...")
            for idx in range(num_samples):
                # Generate random curves and camera offsets
                curv = np.random.uniform(-0.0015, 0.0015)
                offset = np.random.uniform(-0.5, 0.5)
                weather = np.random.choice(["clear", "rain", "fog"])
                tod = np.random.choice(["day", "night"])
                
                # Image frame
                img = self.generator.generate_frame(idx, curvature=curv, lane_change_offset=offset, weather=weather, time_of_day=tod)
                
                # Target lane mask (draw only white lines on black background)
                mask = np.zeros((height, width), dtype=np.uint8)
                
                # Project 3D points
                z_min, z_max, z_step = 2.0, 50.0, 1.0
                pts_left, pts_right = [], []
                
                for z in np.arange(z_min, z_max, z_step):
                    x_curve_offset = 0.5 * curv * (z ** 2)
                    
                    # Left lane (x = -lane_width / 2)
                    x_l = -self.generator.lane_width / 2 + x_curve_offset
                    pt_l = self.generator.project_3d_to_2d(x_l, 0.0, z)
                    if pt_l and (0 <= pt_l[0] < width) and (height//2 <= pt_l[1] < height):
                        pts_left.append((pt_l, z))
                        
                    # Right lane (x = lane_width / 2)
                    x_r = self.generator.lane_width / 2 + x_curve_offset
                    pt_r = self.generator.project_3d_to_2d(x_r, 0.0, z)
                    if pt_r and (0 <= pt_r[0] < width) and (height//2 <= pt_r[1] < height):
                        pts_right.append((pt_r, z))
                        
                # Draw Left Line in Mask
                for i in range(len(pts_left) - 1):
                    p1, z1 = pts_left[i]
                    p2, _ = pts_left[i+1]
                    thickness = max(1, int(15 / z1))
                    cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)
                    
                # Draw Right Line in Mask
                for i in range(len(pts_right) - 1):
                    p1, z1 = pts_right[i]
                    p2, _ = pts_right[i+1]
                    thickness = max(1, int(15 / z1))
                    cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)
                    
                # Preprocess and store
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.images.append(img_rgb)
                self.masks.append(mask)

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            img = self.images[idx]
            mask = self.masks[idx]
            
            # HWC to CHW and normalize
            img_tensor = torch.from_numpy(img.transpose((2, 0, 1))).float() / 255.0
            mask_tensor = torch.from_numpy(mask).float().unsqueeze(0) / 255.0
            
            return img_tensor, mask_tensor

else:
    class SyntheticLaneDataset:
        def __init__(self, *args, **kwargs):
            pass


def train_unet(epochs=8, batch_size=8, lr=0.001, output_path="weights/lane_unet.pth"):
    """Trains the PyTorch U-Net on CPU/GPU and saves weights."""
    if not HAS_TORCH:
        logger.error("PyTorch is not available in this environment. Cannot train U-Net.")
        return False
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Starting training on device: {device}")
    
    # 1. Instantiate dataset and loader
    dataset = SyntheticLaneDataset(num_samples=64)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 2. Instantiate model, loss, optimizer
    model = LaneSegUNet(n_channels=3, n_classes=1).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 3. Training Loop
    logger.info("Training network for semantic segmentation...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * images.size(0)
            
        avg_loss = epoch_loss / len(dataset)
        logger.info(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")
        
    # 4. Save model weights
    torch.save(model.state_dict(), output_path)
    logger.info(f"Model saved to {output_path}")
    return True

if __name__ == "__main__":
    import sys
    # Allow running training script directly
    train_unet()
