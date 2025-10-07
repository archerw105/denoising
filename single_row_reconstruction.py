#!/usr/bin/env python3
"""
Single Row CT Reconstruction - Step by Step
Shows how one detector row becomes one CT image slice
"""

import os
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import iradon
import struct

def reconstruct_single_row_demo(row_number=444):
    """Demonstrate reconstruction of a single detector row"""
    
    print(f"SINGLE ROW RECONSTRUCTION DEMO")
    print(f"="*80)
    print(f"Reconstructing detector row {row_number} into a 2D CT image")
    print(f"="*80)
    
    # Paths
    full_dose_path = "manifest-1759433792473/LDCT-and-Projection-data/C001/01-31-2022-NA-NA-49153/1.000000-Full Dose Projections-31861"
    
    # Get all projection files
    dcm_files = sorted([f for f in os.listdir(full_dose_path) if f.endswith('.dcm')])
    print(f"\nTotal projection files available: {len(dcm_files)}")
    
    # Use subset for faster demo
    num_projections = 360
    indices = np.linspace(0, len(dcm_files)-1, num_projections, dtype=int)
    selected_files = [dcm_files[i] for i in indices]
    
    print(f"Using {num_projections} projections for reconstruction")
    print(f"\nSTEP 1: Collecting detector row {row_number} from all projections...")
    print("-"*80)
    
    # Collect the single row from all projections
    row_data = []
    angles = []
    rescale_slope = None
    rescale_intercept = None
    
    for i, filename in enumerate(selected_files):
        dcm = pydicom.dcmread(os.path.join(full_dose_path, filename))
        proj = dcm.pixel_array  # Shape: (888, 64)
        
        # Get calibration parameters (same for all projections)
        if rescale_slope is None:
            rescale_slope = float(dcm.RescaleSlope)
            rescale_intercept = float(dcm.RescaleIntercept)
        
        # Extract the specific row
        single_row = proj[row_number, :]  # Shape: (64,)
        
        # Get angle from GE private tag (7031,1002)
        angle = 25.28 - struct.unpack('f', dcm[0x7031, 0x1002].value)[0]
        
        row_data.append(single_row)
        angles.append(angle)
        
        if i % 60 == 0:
            print(f"  Angle {angle:6.1f}°: Row {row_number} data = {single_row[:5]}... (first 5 of 64 values)")
    
    # Create sinogram
    sinogram = np.array(row_data).T  # Shape: (64 channels, 360 angles)
    angles = np.array(angles)
    
    print(f"\nSTEP 2: Assembled sinogram")
    print("-"*80)
    print(f"Sinogram shape: {sinogram.shape}")
    print(f"  - {sinogram.shape[0]} detector channels (across patient)")
    print(f"  - {sinogram.shape[1]} projection angles (scanner rotation)")
    
    # Visualize the process
    fig = plt.figure(figsize=(20, 12))
    
    # Show sample projections
    print(f"\nSTEP 3: Visualizing sample projections")
    print("-"*80)
    
    sample_angles_idx = [0, 90, 180, 270]
    for i, angle_idx in enumerate(sample_angles_idx):
        ax = plt.subplot(4, 4, i+1)
        
        # Show full projection
        dcm = pydicom.dcmread(os.path.join(full_dose_path, selected_files[angle_idx]))
        proj = dcm.pixel_array
        
        ax.imshow(proj, cmap='gray', aspect='auto')
        ax.axhline(row_number, color='red', linewidth=2, label=f'Row {row_number}')
        ax.set_title(f'Projection at {angles[angle_idx]:.0f}°')
        ax.set_ylabel('Detector Row')
        ax.set_xlabel('Channel')
        ax.legend(loc='upper right', fontsize=8)
        
        # Show extracted row data
        ax2 = plt.subplot(4, 4, i+5)
        ax2.plot(row_data[angle_idx], 'b-', linewidth=2)
        ax2.set_title(f'Row {row_number} at {angles[angle_idx]:.0f}°')
        ax2.set_xlabel('Detector Channel')
        ax2.set_ylabel('Intensity')
        ax2.grid(True, alpha=0.3)
    
    # Show sinogram
    ax_sino = plt.subplot(4, 4, 9)
    im = ax_sino.imshow(sinogram, cmap='gray', aspect='auto', extent=[0, 360, 64, 0])
    ax_sino.set_title(f'Sinogram (Row {row_number})')
    ax_sino.set_xlabel('Projection Angle (degrees)')
    ax_sino.set_ylabel('Detector Channel')
    plt.colorbar(im, ax=ax_sino)
    
    # Preprocess and reconstruct
    print(f"\nSTEP 4: Preprocessing sinogram")
    print("-"*80)
    print(f"  - Rescale Slope: {rescale_slope:.6f}")
    print(f"  - Rescale Intercept: {rescale_intercept:.6f}")
    
    # Apply DICOM rescale to get calibrated transmission values
    sino_calibrated = sinogram.astype(np.float64) * rescale_slope + rescale_intercept
    # Apply Beer-Lambert law: μL = -ln(I/I₀)
    sino_processed = -np.log(sino_calibrated + 1e-10)
    print(f"  - Applied rescale and log transform (Beer-Lambert law)")
    
    ax_sino2 = plt.subplot(4, 4, 13)
    im2 = ax_sino2.imshow(sino_processed, cmap='gray', aspect='auto', extent=[0, 360, 64, 0])
    ax_sino2.set_title(f'Preprocessed Sinogram')
    ax_sino2.set_xlabel('Projection Angle (degrees)')
    ax_sino2.set_ylabel('Detector Channel')
    plt.colorbar(im2, ax=ax_sino2)
    
    print(f"\nSTEP 5: Filtered Backprojection")
    print("-"*80)
    reconstructed = iradon(sino_processed, theta=angles, circle=True, filter_name='ramp')
    print(f"  - Applied ramp filter")
    print(f"  - Backprojected all angles")
    print(f"  - Reconstructed image shape: {reconstructed.shape}")
    
    # Show reconstruction
    ax_recon = plt.subplot(4, 4, (10, 14))
    ax_recon.imshow(reconstructed, cmap='gray')
    ax_recon.set_title(f'RECONSTRUCTED CT IMAGE\n(from detector row {row_number})', fontsize=12, fontweight='bold')
    ax_recon.axis('off')
    
    # Show a backprojection illustration
    ax_bp = plt.subplot(4, 4, (11, 15))
    # Create a simple backprojection visualization
    bp_demo = np.zeros((64, 64))
    for i in range(0, len(angles), 10):
        angle_rad = np.radians(angles[i])
        for ch in range(64):
            # Simple backprojection line
            t = np.linspace(-1, 1, 64)
            x = (ch - 32)/32 * np.cos(angle_rad) - t * np.sin(angle_rad)
            y = (ch - 32)/32 * np.sin(angle_rad) + t * np.cos(angle_rad)
            x_idx = ((x + 1) * 32).astype(int)
            y_idx = ((y + 1) * 32).astype(int)
            valid = (x_idx >= 0) & (x_idx < 64) & (y_idx >= 0) & (y_idx < 64)
            bp_demo[y_idx[valid], x_idx[valid]] += sino_processed[ch, i]
    
    ax_bp.imshow(bp_demo, cmap='gray')
    ax_bp.set_title('Backprojection Process\n(visualization)', fontsize=10)
    ax_bp.axis('off')
    
    # Statistics
    ax_stats = plt.subplot(4, 4, (12, 16))
    ax_stats.axis('off')
    stats_text = f"""
RECONSTRUCTION SUMMARY
{'='*30}

Input Data:
  • Detector row: {row_number} (of 888)
  • Channels: {sinogram.shape[0]}
  • Projections: {sinogram.shape[1]}
  • Angular range: 0° to 360°

Output Image:
  • Size: {reconstructed.shape[0]}×{reconstructed.shape[1]} pixels
  • Mean value: {reconstructed.mean():.4f}
  • Std dev: {reconstructed.std():.4f}
  • Min/Max: {reconstructed.min():.4f}/{reconstructed.max():.4f}

Process:
  1. Extract row {row_number} from all projections
  2. Build sinogram (64×360)
  3. Preprocess (normalize, invert, log)
  4. Apply ramp filter
  5. Backproject to image space
  6. Get 2D CT slice!
    """
    ax_stats.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                  verticalalignment='center')
    
    plt.suptitle(f'Single Row Reconstruction: Row {row_number} → 2D CT Image', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    print(f"\n{'='*80}")
    print(f"COMPLETE! Detector row {row_number} has been reconstructed into a 2D CT image.")
    print(f"{'='*80}")
    
    return reconstructed, sinogram

if __name__ == "__main__":
    # Reconstruct middle row
    recon, sino = reconstruct_single_row_demo(row_number=444)
