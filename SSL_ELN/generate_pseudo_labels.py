# ============================================================================
# Pseudo-Label Generation Script for SSL-ELN Vinetrunk Segmentation
# ============================================================================
# Purpose: Generate pseudo-labels from trained model for unlabeled images
# Output: Binary PNG masks (0=background, 255=trunk) + train/valid split
# ============================================================================

import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from tqdm import tqdm
import shutil
from sklearn.model_selection import train_test_split

# Add SSL_ELN folder to Python path
ssl_eln_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'SSL_ELN'))
sys.path.insert(0, ssl_eln_path)

from modeling.deeplab import DeepLab, Decoder
from dataset.transforms import Compose, ToTensor, Normalize

def generate_pseudo_labels(
    checkpoint_path='./checkpoints/res101_best.pth',
    unlabeled_txt='../datasets/processed/labeled_data/unlabeled-large.txt',
    data_root='../datasets/processed/vinetrunk_crops_combined',
    output_root='../datasets/processed/vinetrunk_thumbnails_res101',
    train_split=0.8,
    backbone=101
):
    """Generate pseudo-labels for all unlabeled images and organize in train/valid split"""
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cpu':
        print("⚠️ WARNING: Using CPU - this can be very slow!")
    
    # Create folder structure
    print("Creating folder structure...")
    folders = [
        os.path.join(output_root, 'images', 'train'),
        os.path.join(output_root, 'images', 'valid'),
        os.path.join(output_root, 'labels', 'train'),
        os.path.join(output_root, 'labels', 'valid')
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    
    # Load model
    print("Loading model...")
    enc = DeepLab(resnet_name=backbone).to(device)
    dec = Decoder(num_cls=2).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    enc.load_state_dict(checkpoint['enc_state_dict'])
    dec.load_state_dict(checkpoint['dec_state_dict'])
    
    enc.eval()
    dec.eval()
    
    # Load unlabeled image paths
    print("Loading image paths...")
    with open(unlabeled_txt, 'r') as f:
        image_paths = [x.strip() for x in f.readlines()]
    
    print(f"Processing {len(image_paths)} unlabeled images...")
    
    # Transform
    transform = Compose([
        ToTensor(),
        Normalize()
    ])
    
    # Collect successfully processed images
    processed_images = []
    
    with torch.no_grad():
        for img_path in tqdm(image_paths):
            try:
                # Load image
                full_path = os.path.join(data_root, img_path)
                if not os.path.exists(full_path):
                    print(f"⚠️ Image not found: {full_path}")
                    continue
                
                img = Image.open(full_path).convert('RGB')
                original_size = img.size
                
                # Transform
                img_tensor, _ = transform(img, img)  # Dummy target
                img_tensor = img_tensor.unsqueeze(0).to(device)
                
                # Prediction (without autocast if on CPU)
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda'):
                        x4, x1 = enc(img_tensor)
                        cls_output, _ = dec(x4, x1)
                else:
                    x4, x1 = enc(img_tensor)
                    cls_output, _ = dec(x4, x1)
                
                # Resize back to original
                cls_output = F.interpolate(
                    cls_output, 
                    size=original_size[::-1],  # PIL size is (W, H), torch (H, W)
                    mode='bilinear', 
                    align_corners=True
                )
                
                # Prediction: Class 1 is Trunk (white), Class 0 is Background (black)
                predictions = cls_output.argmax(1)
                pred_mask = predictions[0].cpu().numpy().astype(np.uint8)
                
                # Convert to binary image: 1 (Trunk) -> 255 (white), 0 (Background) -> 0 (black)
                pred_mask = pred_mask * 255
                
                # Extract filename (without extension)
                basename = os.path.basename(img_path)
                name_without_ext = os.path.splitext(basename)[0]
                
                # Save temporarily (will be split into train/valid later)
                processed_images.append({
                    'image': img,
                    'label': pred_mask,
                    'name': name_without_ext
                })
                
            except Exception as e:
                print(f"❌ Error processing {img_path}: {e}")
                continue
    
    print(f"\n✓ {len(processed_images)} images successfully processed")
    
    # Train/Valid Split
    print(f"\nSplitting data ({int(train_split*100)}/{int((1-train_split)*100)} split)...")
    
    train_data, valid_data = train_test_split(
        processed_images, 
        train_size=train_split, 
        random_state=42,
        shuffle=True
    )
    
    # Save training set
    print("Saving training set...")
    for item in tqdm(train_data):
        # Save image as PNG
        img_path = os.path.join(output_root, 'images', 'train', f"{item['name']}.png")
        item['image'].save(img_path, format='PNG')
        
        # Save label as PNG (with _label suffix)
        label_path = os.path.join(output_root, 'labels', 'train', f"{item['name']}_label.png")
        Image.fromarray(item['label'], mode='L').save(label_path, format='PNG')
    
    # Save validation set
    print("Saving validation set...")
    for item in tqdm(valid_data):
        # Save image as PNG
        img_path = os.path.join(output_root, 'images', 'val', f"{item['name']}.png")
        item['image'].save(img_path, format='PNG')
        
        # Save label as PNG (with _label suffix)
        label_path = os.path.join(output_root, 'labels', 'val', f"{item['name']}_label.png")
        Image.fromarray(item['label'], mode='L').save(label_path, format='PNG')
    
    # Create info file
    info_path = os.path.join(output_root, 'dataset_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"Dataset: Vinetrunk Pseudo-Labels\n")
        f.write(f"Generated from checkpoint: {checkpoint_path}\n")
        f.write(f"Total images: {len(processed_images)}\n")
        f.write(f"Training images: {len(train_data)}\n")
        f.write(f"Validation images: {len(valid_data)}\n")
        f.write(f"Split ratio: {train_split}/{1-train_split}\n")
        f.write(f"\nNaming convention:\n")
        f.write(f"  Images: <name>.png\n")
        f.write(f"  Labels: <name>_label.png\n")
        f.write(f"\nLabel values:\n")
        f.write(f"  Background: 0 (black)\n")
        f.write(f"  Trunk: 255 (white)\n")
    
    print("\n=== Summary ===")
    print(f"Total: {len(processed_images)} images")
    print(f"Training: {len(train_data)} images")
    print(f"Validation: {len(valid_data)} images")
    print(f"\n✓ Dataset saved in: {output_root}")
    print(f"  📁 images/train: {len(train_data)} images (.png)")
    print(f"  📁 images/valid: {len(valid_data)} images (.png)")
    print(f"  📁 labels/train: {len(train_data)} labels (*_label.png)")
    print(f"  📁 labels/valid: {len(valid_data)} labels (*_label.png)")
    print(f"\nLabel values: Background=0 (black), Trunk=255 (white)")

# Execute
if __name__ == "__main__":
    generate_pseudo_labels(
        checkpoint_path='./checkpoints/res101_best.pth',
        backbone=101
    )