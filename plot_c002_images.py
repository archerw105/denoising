#!/usr/bin/env python3
"""
Plot Full Dose vs Low Dose CT Images from C002 dataset
"""

import os
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import denoise_tv_chambolle, denoise_nl_means, estimate_sigma
from skimage.filters import gaussian, median
from scipy.ndimage import median_filter
import cv2

def apply_denoising_methods(img):
    """Apply various classical denoising methods"""
    
    # Normalize to [0, 1] for some methods
    img_norm = (img - img.min()) / (img.max() - img.min())
    
    # 1. Gaussian smoothing
    gaussian_denoised = gaussian(img_norm, sigma=1.0)
    
    # 2. Median filter
    median_denoised = median_filter(img_norm, size=3)
    
    # 3. Bilateral filter (preserves edges)
    bilateral_denoised = cv2.bilateralFilter(
        img_norm.astype(np.float32), d=5, sigmaColor=0.1, sigmaSpace=5
    )
    
    # 4. Non-local means
    sigma_est = estimate_sigma(img_norm)
    nlm_denoised = denoise_nl_means(
        img_norm, h=0.8*sigma_est, fast_mode=True, patch_size=5, patch_distance=6
    )
    
    # 5. Total Variation denoising
    tv_denoised = denoise_tv_chambolle(img_norm, weight=0.1)
    
    # Convert back to original range
    img_min, img_max = img.min(), img.max()
    results = {
        'Gaussian': gaussian_denoised * (img_max - img_min) + img_min,
        'Median': median_denoised * (img_max - img_min) + img_min,
        'Bilateral': bilateral_denoised * (img_max - img_min) + img_min,
        'NLM': nlm_denoised * (img_max - img_min) + img_min,
        'TV': tv_denoised * (img_max - img_min) + img_min,
    }
    
    return results

def plot_dose_comparison():
    """Compare full dose and low dose reconstructed CT images"""
    
    full_dose_path = "manifest-1759788854740/LDCT-and-Projection-data/C002/12-23-2021-NA-NA-62464/1.000000-Full Dose Images-22038"
    low_dose_path = "manifest-1759788854740/LDCT-and-Projection-data/C002/12-23-2021-NA-NA-62464/1.000000-Low Dose Images-39882"
    
    # Get all DICOM files
    full_files = sorted([f for f in os.listdir(full_dose_path) if f.endswith('.dcm')])
    low_files = sorted([f for f in os.listdir(low_dose_path) if f.endswith('.dcm')])
    
    print(f"Full Dose Images: {len(full_files)}")
    print(f"Low Dose Images: {len(low_files)}")
    
    # Select some slices to display (beginning, middle, end)
    num_slices = len(full_files)
    indices = [
        num_slices // 4,
        num_slices // 2,
        3 * num_slices // 4
    ]
    
    # Create figure
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle('C002: Full Dose vs Low Dose vs Difference', fontsize=16, fontweight='bold')
    
    for row, idx in enumerate(indices):
        # Load full dose
        full_dcm = pydicom.dcmread(os.path.join(full_dose_path, full_files[idx]))
        full_img = full_dcm.pixel_array.astype(np.float64)
        
        # Apply rescale if available
        if hasattr(full_dcm, 'RescaleSlope') and hasattr(full_dcm, 'RescaleIntercept'):
            full_img = full_img * float(full_dcm.RescaleSlope) + float(full_dcm.RescaleIntercept)
        
        # Load low dose
        low_dcm = pydicom.dcmread(os.path.join(low_dose_path, low_files[idx]))
        low_img = low_dcm.pixel_array.astype(np.float64)
        
        # Apply rescale if available
        if hasattr(low_dcm, 'RescaleSlope') and hasattr(low_dcm, 'RescaleIntercept'):
            low_img = low_img * float(low_dcm.RescaleSlope) + float(low_dcm.RescaleIntercept)
        
        # Calculate difference
        diff_img = np.abs(full_img - low_img)
        
        # Display full dose
        axes[row, 0].imshow(full_img, cmap='gray', vmin=-1000, vmax=1000)
        axes[row, 0].set_title(f'Full Dose - Slice {idx+1}')
        axes[row, 0].axis('off')
        
        # Display low dose
        axes[row, 1].imshow(low_img, cmap='gray', vmin=-1000, vmax=1000)
        axes[row, 1].set_title(f'Low Dose - Slice {idx+1}')
        axes[row, 1].axis('off')
        
        # Display difference
        axes[row, 2].imshow(diff_img, cmap='hot', vmin=0, vmax=200)
        axes[row, 2].set_title(f'Difference (|Full - Low|)')
        axes[row, 2].axis('off')
        
        # Print statistics
        print(f"\nSlice {idx+1}:")
        print(f"  Full Dose - Mean: {full_img.mean():.1f} HU, Std: {full_img.std():.1f} HU")
        print(f"  Low Dose  - Mean: {low_img.mean():.1f} HU, Std: {low_img.std():.1f} HU")
        print(f"  Noise ratio: {low_img.std() / full_img.std():.2f}x")
    
    plt.tight_layout()
    plt.show()
    
    # Create a detailed comparison for one slice
    mid_idx = num_slices // 2
    full_dcm = pydicom.dcmread(os.path.join(full_dose_path, full_files[mid_idx]))
    full_img = full_dcm.pixel_array.astype(np.float64)
    if hasattr(full_dcm, 'RescaleSlope') and hasattr(full_dcm, 'RescaleIntercept'):
        full_img = full_img * float(full_dcm.RescaleSlope) + float(full_dcm.RescaleIntercept)
    
    low_dcm = pydicom.dcmread(os.path.join(low_dose_path, low_files[mid_idx]))
    low_img = low_dcm.pixel_array.astype(np.float64)
    if hasattr(low_dcm, 'RescaleSlope') and hasattr(low_dcm, 'RescaleIntercept'):
        low_img = low_img * float(low_dcm.RescaleSlope) + float(low_dcm.RescaleIntercept)
    
    # Zoom in on a region
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Detailed Comparison - Slice {mid_idx+1}', fontsize=14, fontweight='bold')
    
    # Full images
    axes[0, 0].imshow(full_img, cmap='gray', vmin=-1000, vmax=1000)
    axes[0, 0].set_title('Full Dose')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(low_img, cmap='gray', vmin=-1000, vmax=1000)
    axes[0, 1].set_title('Low Dose')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(np.abs(full_img - low_img), cmap='hot', vmin=0, vmax=200)
    axes[0, 2].set_title('Difference')
    axes[0, 2].axis('off')
    
    # Zoomed regions (center)
    h, w = full_img.shape
    crop_size = 128
    y1, y2 = h//2 - crop_size//2, h//2 + crop_size//2
    x1, x2 = w//2 - crop_size//2, w//2 + crop_size//2
    
    axes[1, 0].imshow(full_img[y1:y2, x1:x2], cmap='gray', vmin=-1000, vmax=1000)
    axes[1, 0].set_title('Full Dose (Zoomed)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(low_img[y1:y2, x1:x2], cmap='gray', vmin=-1000, vmax=1000)
    axes[1, 1].set_title('Low Dose (Zoomed)')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(np.abs(full_img[y1:y2, x1:x2] - low_img[y1:y2, x1:x2]), cmap='hot', vmin=0, vmax=200)
    axes[1, 2].set_title('Difference (Zoomed)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Apply denoising methods to middle slice
    print("\n" + "="*80)
    print("Applying classical denoising methods to low dose image...")
    print("="*80)
    
    denoised_results = apply_denoising_methods(low_img)
    
    # Plot comparison of denoising methods
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f'Classical Denoising Methods - Slice {mid_idx+1}', fontsize=16, fontweight='bold')
    
    # Original images
    axes[0, 0].imshow(full_img, cmap='gray', vmin=-1000, vmax=1000)
    axes[0, 0].set_title('Full Dose (Reference)')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(low_img, cmap='gray', vmin=-1000, vmax=1000)
    axes[0, 1].set_title('Low Dose (Noisy)')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(denoised_results['Gaussian'], cmap='gray', vmin=-1000, vmax=1000)
    axes[0, 2].set_title('Gaussian Filter')
    axes[0, 2].axis('off')
    
    axes[0, 3].imshow(denoised_results['Median'], cmap='gray', vmin=-1000, vmax=1000)
    axes[0, 3].set_title('Median Filter')
    axes[0, 3].axis('off')
    
    axes[1, 0].imshow(denoised_results['Bilateral'], cmap='gray', vmin=-1000, vmax=1000)
    axes[1, 0].set_title('Bilateral Filter')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(denoised_results['NLM'], cmap='gray', vmin=-1000, vmax=1000)
    axes[1, 1].set_title('Non-Local Means')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(denoised_results['TV'], cmap='gray', vmin=-1000, vmax=1000)
    axes[1, 2].set_title('Total Variation')
    axes[1, 2].axis('off')
    
    # Show difference from full dose for TV (best method typically)
    axes[1, 3].imshow(np.abs(full_img - denoised_results['TV']), cmap='hot', vmin=0, vmax=200)
    axes[1, 3].set_title('TV vs Full Dose (Diff)')
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Calculate metrics
    print("\n" + "="*80)
    print("DENOISING METRICS (compared to Full Dose)")
    print("="*80)
    
    def calc_metrics(denoised, reference):
        mse = np.mean((denoised - reference)**2)
        psnr = 10 * np.log10(np.max(reference)**2 / mse) if mse > 0 else float('inf')
        mae = np.mean(np.abs(denoised - reference))
        return mse, psnr, mae
    
    print(f"{'Method':<20} {'MSE':>12} {'PSNR (dB)':>12} {'MAE':>12}")
    print("-"*60)
    
    # Low dose (no denoising)
    mse, psnr, mae = calc_metrics(low_img, full_img)
    print(f"{'Low Dose (Original)':<20} {mse:>12.2f} {psnr:>12.2f} {mae:>12.2f}")
    
    # Denoised versions
    for method, denoised in denoised_results.items():
        mse, psnr, mae = calc_metrics(denoised, full_img)
        print(f"{method:<20} {mse:>12.2f} {psnr:>12.2f} {mae:>12.2f}")

if __name__ == "__main__":
    plot_dose_comparison()

