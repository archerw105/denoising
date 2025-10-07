#!/usr/bin/env python3
"""
LDCT vs Full Dose Image Comparison
Load and display low dose vs full dose CT image pairs
"""

import os
import pydicom
import numpy as np
import matplotlib.pyplot as plt

def load_ldct_data(base_path, series_name, num_samples=3):
    """Load LDCT projection/image data"""
    full_path = os.path.join(base_path, series_name)
    
    if not os.path.exists(full_path):
        print(f"Path not found: {full_path}")
        return None, None
    
    # Get all .dcm files
    dcm_files = []
    for f in sorted(os.listdir(full_path))[:num_samples*50]:  # Sample more files to get variety
        if f.endswith('.dcm'):
            try:
                dcm = pydicom.dcmread(os.path.join(full_path, f))
                dcm_files.append(dcm)
            except:
                continue
    
    if not dcm_files:
        print("No valid DICOM files found")
        return None, None
    
    # Sort by instance number
    dcm_files.sort(key=lambda d: int(getattr(d, 'InstanceNumber', 0)))
    
    # Take evenly spaced samples
    if len(dcm_files) > num_samples:
        indices = np.linspace(0, len(dcm_files)-1, num_samples, dtype=int)
        dcm_files = [dcm_files[i] for i in indices]
    
    return dcm_files

def compare_ldct_pairs():
    """Compare low dose vs full dose CT data"""
    
    print("LDCT vs FULL DOSE COMPARISON")
    print("="*80)
    
    base_path = "/Users/archerwang/denoising/manifest-1759433792473/LDCT-and-Projection-data/C001/01-31-2022-NA-NA-49153"
    
    # Load both datasets
    print("Loading Full Dose data...")
    full_dose_files = load_ldct_data(base_path, "1.000000-Full Dose Projections-31861", num_samples=3)
    
    print("Loading Low Dose data...")
    low_dose_files = load_ldct_data(base_path, "1.000000-Low Dose Projections-81735", num_samples=3)
    
    if full_dose_files is None or low_dose_files is None:
        print("Failed to load data")
        return
    
    print(f"Loaded {len(full_dose_files)} full dose and {len(low_dose_files)} low dose samples")
    
    # Analyze first file to understand data type
    if full_dose_files:
        dcm = full_dose_files[0]
        print(f"\nData Analysis:")
        print(f"- Modality: {getattr(dcm, 'Modality', 'Unknown')}")
        print(f"- Image Type: {getattr(dcm, 'ImageType', 'Unknown')}")
        print(f"- Series Description: {getattr(dcm, 'SeriesDescription', 'Unknown')}")
        print(f"- Image shape: {dcm.pixel_array.shape}")
        print(f"- Pixel data type: {dcm.pixel_array.dtype}")
        print(f"- Value range: {dcm.pixel_array.min()} to {dcm.pixel_array.max()}")
    
    # Display comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Low Dose vs Full Dose CT Comparison', fontsize=16)
    
    for i in range(min(3, len(full_dose_files), len(low_dose_files))):
        # Full dose (top row)
        full_img = full_dose_files[i].pixel_array
        axes[0, i].imshow(full_img, cmap='gray')
        axes[0, i].set_title(f'Full Dose - Sample {i+1}')
        axes[0, i].axis('off')
        
        # Low dose (bottom row)
        low_img = low_dose_files[i].pixel_array
        axes[1, i].imshow(low_img, cmap='gray')
        axes[1, i].set_title(f'Low Dose - Sample {i+1}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Calculate and display statistics
    print("\nIMAGE STATISTICS:")
    print("="*60)
    
    for i in range(min(3, len(full_dose_files), len(low_dose_files))):
        full_img = full_dose_files[i].pixel_array
        low_img = low_dose_files[i].pixel_array
        
        print(f"\nSample {i+1}:")
        print(f"  Full Dose - Mean: {full_img.mean():.2f}, Std: {full_img.std():.2f}")
        print(f"  Low Dose  - Mean: {low_img.mean():.2f}, Std: {low_img.std():.2f}")
        print(f"  Noise Ratio (Low/Full): {low_img.std()/full_img.std():.2f}")
    
    print("\nDATASET INFO:")
    print("="*60)
    print("This appears to be projection data (sinograms) rather than")
    print("reconstructed CT images. Each file represents X-ray projections")
    print("at different angles during CT acquisition.")
    print("- Full Dose: Higher X-ray exposure, less noise")
    print("- Low Dose: Lower X-ray exposure, more noise")
    print("- These would typically be reconstructed into CT images")

if __name__ == "__main__":
    compare_ldct_pairs()
