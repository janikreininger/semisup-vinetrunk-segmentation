# ============================================================================
# Model Evaluation Script for SSL-ELN Vinetrunk Segmentation
# ============================================================================
# Purpose: Quantitative evaluation with metrics (mIoU, Precision, Recall, F1)
# Output: Numerical metrics, confusion matrix, JSON/TXT reports
# ============================================================================

import sys
import os
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Add SSL_ELN folder to Python path
ssl_eln_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'SSL_ELN'))
sys.path.insert(0, ssl_eln_path)

import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import json
from datetime import datetime

from modeling.deeplab import DeepLab, Decoder
from dataset.dataloader import dataloader
from dataset.transforms import *
from dataset.common import ConfusionMatrix

def evaluate_model(
    checkpoint_path='checkpoints/res101_best.pth',
    data_root='../datasets/processed/labeled_data',
    backbone=101,
    save_results=True,
    use_cuda=True
):
    """
    Evaluates a trained SSL-ELN model on the validation set.
    
    Args:
        checkpoint_path: Path to model checkpoint (.pth file)
        data_root: Path to dataset root directory
        backbone: ResNet backbone (50 or 101)
        save_results: Save results as JSON and TXT
        use_cuda: Use GPU if available
    
    Returns:
        results_dict: Dictionary with all evaluation metrics
    """
    # Ensure we're in the SSL_ELN root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    os.chdir(root_dir)
    
    device = torch.device('cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu')
    print("="*70)
    print("STARTING EVALUATION")
    print("="*70)
    print(f"Working directory: {os.getcwd()}")
    print(f"Device: {device}")
    
    # Load model checkpoint
    print(f"\n[1/4] Loading checkpoint: {checkpoint_path}")
    enc = DeepLab(resnet_name=backbone).to(device)
    dec = Decoder(num_cls=2).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    enc.load_state_dict(checkpoint['enc_state_dict'])
    dec.load_state_dict(checkpoint['dec_state_dict'])
    
    epoch = checkpoint.get('epoch', 'unknown')
    print(f"      Loaded from epoch: {epoch}")
    print(f"      Encoder params: {len(checkpoint['enc_state_dict'])}")
    print(f"      Decoder params: {len(checkpoint['dec_state_dict'])}")
    
    enc.eval()
    dec.eval()
    
    # Load validation dataset
    print(f"\n[2/4] Loading validation dataset from: {data_root}")
    transform_val = Compose([
        ToTensor(),
        Normalize()
    ])
    
    val_dataset = dataloader(
        root=data_root,
        image_set='valid',
        transforms=transform_val,
        label_state=True,
        data_set='vine'
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0 if device.type == 'cpu' else 4,
        pin_memory=device.type == 'cuda'
    )
    
    print(f"      Validation samples: {len(val_dataset)}")
    print(f"      Batch size: 4")
    
    # Run evaluation
    print(f"\n[3/4] Evaluating model...")
    conf_mat = ConfusionMatrix(num_classes=2)
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Processing batches"):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    x4, x1 = enc(images)
                    cls_output, _ = dec(x4, x1)
            else:
                x4, x1 = enc(images)
                cls_output, _ = dec(x4, x1)
            
            # Resize to original size
            cls_output = torch.nn.functional.interpolate(
                cls_output,
                size=labels.size()[1:],
                mode='bilinear',
                align_corners=True
            )
            
            predictions = cls_output.argmax(1)
            
            # Update confusion matrix
            conf_mat.update(labels, cls_output)
            
            # Store for additional metrics
            all_predictions.extend(predictions.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
    
    # Calculate metrics
    print(f"\n[4/4] Computing metrics...")
    acc_global, acc, iu = conf_mat.compute()
    
    metrics = {
        'mean_iou': iu.mean().item(),
        'iou_per_class': iu.cpu().numpy(),
        'precision': acc[0].item() if len(acc) > 0 else 0.0,
        'recall': iu[0].item() if len(iu) > 0 else 0.0
    }
    
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Calculate pixel accuracy
    pixel_accuracy = np.mean(all_predictions == all_labels) * 100
    
    # Calculate Precision, Recall and F1-Score for Trunk class
    trunk_mask_gt = (all_labels == 0)
    trunk_mask_pred = (all_predictions == 0)
    
    tp = np.sum(trunk_mask_gt & trunk_mask_pred)
    fp = np.sum(~trunk_mask_gt & trunk_mask_pred)
    fn = np.sum(trunk_mask_gt & ~trunk_mask_pred)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * precision * recall / (precision + recall + 1e-8)
    
    # Pixel counts per class
    unique_labels, label_counts = np.unique(all_labels, return_counts=True)
    unique_preds, pred_counts = np.unique(all_predictions, return_counts=True)
    
    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Epoch: {epoch}")
    print(f"Dataset: {data_root}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Total pixels evaluated: {len(all_labels):,}")
    
    print("\n" + "-"*70)
    print("OVERALL METRICS")
    print("-"*70)
    print(f"Pixel Accuracy:        {pixel_accuracy:.2f}%")
    print(f"Mean IoU (mIoU):       {metrics['mean_iou']*100:.2f}%")
    print(f"Precision (Trunk):     {precision*100:.2f}%")
    print(f"Recall (Trunk):        {recall*100:.2f}%")
    print(f"F1-Score (Trunk):      {f1_score*100:.2f}%")
    
    print("\n" + "-"*70)
    print("PER-CLASS METRICS")
    print("-"*70)
    class_names = ['Trunk', 'Background']
    
    for i, class_name in enumerate(class_names):
        iou = metrics['iou_per_class'][i]
        print(f"\nClass {i}: {class_name}")
        print(f"  IoU:                 {iou*100:.2f}%")
        
        gt_count = label_counts[unique_labels == i][0] if i in unique_labels else 0
        pred_count = pred_counts[unique_preds == i][0] if i in unique_preds else 0
        print(f"  Ground Truth Pixels: {gt_count:,} ({gt_count/len(all_labels)*100:.2f}%)")
        print(f"  Predicted Pixels:    {pred_count:,} ({pred_count/len(all_predictions)*100:.2f}%)")
    
    print("\n" + "-"*70)
    print("CONFUSION MATRIX")
    print("-"*70)
    
    # Calculate confusion matrix manually
    cm = np.zeros((2, 2), dtype=np.int64)
    for true_label in range(2):
        for pred_label in range(2):
            cm[true_label, pred_label] = np.sum((all_labels == true_label) & (all_predictions == pred_label))
    
    print("\n                Predicted")
    print("              Trunk   Background")
    print(f"True Trunk    {cm[0,0]:8,}  {cm[0,1]:8,}")
    print(f"     Backgr.  {cm[1,0]:8,}  {cm[1,1]:8,}")
    print("\n" + "="*70)
    
    # Save results
    if save_results:
        results_dict = {
            'checkpoint': checkpoint_path,
            'epoch': int(epoch) if isinstance(epoch, (int, np.integer)) else epoch,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': {
                'root': data_root,
                'num_samples': len(val_dataset),
                'total_pixels': int(len(all_labels))
            },
            'overall_metrics': {
                'pixel_accuracy': float(pixel_accuracy),
                'mean_iou': float(metrics['mean_iou'] * 100),
                'precision': float(precision * 100),
                'recall': float(recall * 100),
                'f1_score': float(f1_score * 100)
            },
            'per_class_metrics': {
                'trunk': {
                    'iou': float(metrics['iou_per_class'][0] * 100),
                    'gt_pixels': int(label_counts[unique_labels == 0][0] if 0 in unique_labels else 0),
                    'pred_pixels': int(pred_counts[unique_preds == 0][0] if 0 in unique_preds else 0)
                },
                'background': {
                    'iou': float(metrics['iou_per_class'][1] * 100),
                    'gt_pixels': int(label_counts[unique_labels == 1][0] if 1 in unique_labels else 0),
                    'pred_pixels': int(pred_counts[unique_preds == 1][0] if 1 in unique_preds else 0)
                }
            },
            'confusion_matrix': cm.tolist()
        }
        
        # Create metrics folder in evaluation directory
        output_dir = os.path.join(script_dir, 'metrics')
        os.makedirs(output_dir, exist_ok=True)
        
        base_name = os.path.basename(checkpoint_path).replace('.pth', '')
        
        # Save JSON (machine-readable)
        json_path = os.path.join(output_dir, f'{base_name}_eval.json')
        with open(json_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
        print(f"\n✓ JSON results saved to: {json_path}")
        
        # Save TXT (human-readable for thesis)
        txt_path = os.path.join(output_dir, f'{base_name}_eval.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("EVALUATION RESULTS\n")
            f.write("="*70 + "\n\n")
            f.write(f"Checkpoint: {checkpoint_path}\n")
            f.write(f"Epoch: {epoch}\n")
            f.write(f"Timestamp: {results_dict['timestamp']}\n")
            f.write(f"Validation samples: {len(val_dataset)}\n")
            f.write(f"Total pixels: {len(all_labels):,}\n\n")
            
            f.write("-"*70 + "\n")
            f.write("OVERALL METRICS\n")
            f.write("-"*70 + "\n")
            f.write(f"Pixel Accuracy:   {pixel_accuracy:.2f}%\n")
            f.write(f"Mean IoU:         {metrics['mean_iou']*100:.2f}%\n")
            f.write(f"Precision:        {precision*100:.2f}%\n")
            f.write(f"Recall:           {recall*100:.2f}%\n")
            f.write(f"F1-Score:         {f1_score*100:.2f}%\n\n")
            
            f.write("-"*70 + "\n")
            f.write("PER-CLASS METRICS\n")
            f.write("-"*70 + "\n\n")
            for i, class_name in enumerate(class_names):
                iou = metrics['iou_per_class'][i]
                gt_count = label_counts[unique_labels == i][0] if i in unique_labels else 0
                pred_count = pred_counts[unique_preds == i][0] if i in unique_preds else 0
                f.write(f"Class {i}: {class_name}\n")
                f.write(f"  IoU:              {iou*100:.2f}%\n")
                f.write(f"  GT Pixels:        {gt_count:,} ({gt_count/len(all_labels)*100:.2f}%)\n")
                f.write(f"  Predicted Pixels: {pred_count:,} ({pred_count/len(all_predictions)*100:.2f}%)\n\n")
            
            f.write("-"*70 + "\n")
            f.write("CONFUSION MATRIX\n")
            f.write("-"*70 + "\n\n")
            f.write("                Predicted\n")
            f.write("              Trunk   Background\n")
            f.write(f"True Trunk    {cm[0,0]:8,}  {cm[0,1]:8,}\n")
            f.write(f"     Backgr.  {cm[1,0]:8,}  {cm[1,1]:8,}\n\n")
            f.write("="*70 + "\n")
        
        print(f"✓ Text results saved to: {txt_path}")
    
    return results_dict

if __name__ == "__main__":
    # Example usage: Evaluate ResNet-101 model
    evaluate_model(
        checkpoint_path='checkpoints/res101_best.pth',
        data_root='../datasets/processed/labeled_data',
        backbone=101,
        save_results=True,
        use_cuda=False  # Set to True if GPU is available
    )