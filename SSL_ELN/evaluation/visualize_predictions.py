# ============================================================================
# Prediction Visualization Script for SSL-ELN Vinetrunk Segmentation
# ============================================================================
# Purpose: Visual inspection of model predictions
# Output: 4-panel images (Original, Prediction, Confidence, Overlay)
# ============================================================================

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add SSL_ELN folder to Python path
ssl_eln_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'SSL_ELN'))
sys.path.insert(0, ssl_eln_path)

from modeling.deeplab import DeepLab, Decoder
from dataset.transforms import Compose, ToTensor, Normalize

def visualize_predictions(
    checkpoint_path='../checkpoints/res50_best.pth',
    data_root='../datasets/raw/vineset_thumbnails/images',
    image_paths=None,
    output_dir='./predictions/',
    num_samples=10,
    backbone=50,
    device='auto'
):
    """Visualize predictions with overlay (CPU/GPU compatible)"""
    
    # Auto-detect device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {device}")
    
    # Ensure we're in the SSL_ELN root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    os.chdir(root_dir)
    
    # Create predictions folder in evaluation directory
    output_dir = os.path.join(script_dir, 'predictions')
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    enc = DeepLab(resnet_name=backbone).to(device)
    dec = Decoder(num_cls=2).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    enc.load_state_dict(checkpoint['enc_state_dict'])
    dec.load_state_dict(checkpoint['dec_state_dict'])
    
    enc.eval()
    dec.eval()
    
    # Load image paths
    if image_paths is None:
        unlabeled_txt = os.path.join(data_root, 'unseen_images_list.txt')
        print(f"Loading unlabeled images from: {unlabeled_txt}")
        
        with open(unlabeled_txt, 'r') as f:
            image_paths = [x.strip() for x in f.readlines()]
        
        import random
        image_paths = random.sample(image_paths, min(num_samples, len(image_paths)))
    
    # Transform
    transform = Compose([
        ToTensor(),
        Normalize()
    ])
    
    print(f"Processing {len(image_paths)} images...")
    
    with torch.no_grad():
        for idx, img_path in enumerate(tqdm(image_paths)):
            # Load image
            full_path = os.path.join(data_root, img_path)
            
            if not os.path.exists(full_path):
                print(f"⚠️ Warning: Image not found: {full_path}")
                continue
            
            img = Image.open(full_path).convert('RGB')
            original_size = img.size
            
            # Transform
            img_tensor, _ = transform(img, img)
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            # Prediction
            if device == 'cuda':
                with torch.amp.autocast('cuda'):
                    x4, x1 = enc(img_tensor)
                    cls_output, _ = dec(x4, x1)
            else:
                x4, x1 = enc(img_tensor)
                cls_output, _ = dec(x4, x1)
            
            # Resize
            cls_output = F.interpolate(
                cls_output,
                size=original_size[::-1],
                mode='bilinear',
                align_corners=True
            )
            
            # Prediction + Confidence
            probs = F.softmax(cls_output, dim=1)
            max_probs, predictions = torch.max(probs, dim=1)
            
            pred_mask = predictions[0].cpu().numpy()
            confidence = max_probs[0].cpu().numpy()
            
            # Visualization
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            # Original
            axes[0].imshow(img)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # Prediction
            axes[1].imshow(pred_mask, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title('Prediction\n(0=Background, 1=Trunk)')
            axes[1].axis('off')
            
            # Confidence Map
            im = axes[2].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
            axes[2].set_title('Confidence Map')
            axes[2].axis('off')
            plt.colorbar(im, ax=axes[2], fraction=0.046)
            
            # Overlay
            img_array = np.array(img)
            overlay = img_array.copy()
            
            trunk_mask = pred_mask == 1
            overlay[trunk_mask] = overlay[trunk_mask] * 0.5 + np.array([255, 0, 0]) * 0.5
            
            axes[3].imshow(overlay.astype(np.uint8))
            axes[3].set_title('Overlay (Trunk=Red)')
            axes[3].axis('off')
            
            plt.tight_layout()
            
            basename = os.path.basename(img_path).split('.')[0]
            save_path = os.path.join(output_dir, f'{basename}_prediction.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
    
    print(f"\n✓ Visualizations saved to: {output_dir}")

# Execute
if __name__ == '__main__':
    visualize_predictions(
        checkpoint_path='../checkpoints/res50_best.pth',
        data_root='../datasets/raw/vineset_thumbnails/images',
        num_samples=20,
        backbone=50,  
        device='cpu'  # Set to 'cuda' or 'auto' if GPU is available
    )