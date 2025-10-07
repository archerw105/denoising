#!/usr/bin/env python3
"""
Plot Raw CT Projection Data
Visualize the sinogram data from LDCT dataset
"""

import os
import sys
sys.path.append('/opt/anaconda3/lib/python3.11/site-packages')  # Try common conda path
import pydicom
import numpy as np
import matplotlib.pyplot as plt

def load_projection_samples(projection_path, num_samples=5):
    """Load sample projection files"""
    if not os.path.exists(projection_path):
        print(f"Path not found: {projection_path}")
        return None
    
    # Get all DICOM files
    dcm_files = sorted([f for f in os.listdir(projection_path) if f.endswith('.dcm')])
    
    if len(dcm_files) == 0:
        print("No DICOM files found")
        return None
    
    print(f"Found {len(dcm_files)} projection files")
    
    # Sample evenly across the dataset
    indices = np.linspace(0, len(dcm_files)-1, num_samples, dtype=int)
    
    projections = []
    for i, idx in enumerate(indices):
        try:
            dcm_path = os.path.join(projection_path, dcm_files[idx])
            dcm = pydicom.dcmread(dcm_path)
            projections.append({
                'data': dcm.pixel_array,
                'filename': dcm_files[idx],
                'angle_approx': (idx / len(dcm_files)) * 360,  # Approximate angle
                'dcm': dcm
            })
            print(f"Loaded projection {i+1}: {dcm_files[idx]} (approx {projections[-1]['angle_approx']:.1f}°)")
        except Exception as e:
            print(f"Failed to load {dcm_files[idx]}: {e}")
    
    return projections

def plot_raw_projections():
    """Plot raw CT projection data"""
    
    print("PLOTTING RAW CT PROJECTION DATA")
    print("="*80)
    
    # Paths to projection data
    full_dose_path = "manifest-1759433792473/LDCT-and-Projection-data/C001/01-31-2022-NA-NA-49153/1.000000-Full Dose Projections-31861"
    low_dose_path = "manifest-1759433792473/LDCT-and-Projection-data/C001/01-31-2022-NA-NA-49153/1.000000-Low Dose Projections-81735"
    
    # Load samples from both datasets
    print("\nLoading Full Dose projections...")
    full_projections = load_projection_samples(full_dose_path, num_samples=5)
    
    print("\nLoading Low Dose projections...")
    low_projections = load_projection_samples(low_dose_path, num_samples=5)
    
    if not full_projections or not low_projections:
        print("Failed to load projection data")
        return
    
    # Analyze first projection
    first_proj = full_projections[0]
    print(f"\nPROJECTION DATA ANALYSIS:")
    print(f"- Image shape: {first_proj['data'].shape}")
    print(f"- Data type: {first_proj['data'].dtype}")
    print(f"- Value range: {first_proj['data'].min()} to {first_proj['data'].max()}")
    print(f"- Series Description: {getattr(first_proj['dcm'], 'SeriesDescription', 'Unknown')}")
    
    # Plot comparison: Full Dose vs Low Dose
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle('Raw CT Projections: Full Dose (top) vs Low Dose (bottom)', fontsize=16)
    
    for i in range(5):
        # Full dose projections (top row)
        full_data = full_projections[i]['data']
        axes[0, i].imshow(full_data, cmap='gray', aspect='auto')
        axes[0, i].set_title(f'Full Dose\n~{full_projections[i]["angle_approx"]:.0f}°')
        axes[0, i].axis('off')
        
        # Low dose projections (bottom row)
        low_data = low_projections[i]['data']
        axes[1, i].imshow(low_data, cmap='gray', aspect='auto')
        axes[1, i].set_title(f'Low Dose\n~{low_projections[i]["angle_approx"]:.0f}°')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Plot a single projection in detail
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Full dose detail
    full_data = full_projections[2]['data']  # Middle projection
    axes[0].imshow(full_data, cmap='gray', aspect='auto')
    axes[0].set_title('Full Dose Projection (Detail)')
    axes[0].set_xlabel('Detector Channel')
    axes[0].set_ylabel('Detector Row')
    
    # Low dose detail
    low_data = low_projections[2]['data']
    axes[1].imshow(low_data, cmap='gray', aspect='auto')
    axes[1].set_title('Low Dose Projection (Detail)')
    axes[1].set_xlabel('Detector Channel')
    axes[1].set_ylabel('Detector Row')
    
    plt.tight_layout()
    plt.show()
    
    # Show noise comparison
    print(f"\nNOISE ANALYSIS (Middle Projection):")
    print(f"Full Dose - Mean: {full_data.mean():.1f}, Std: {full_data.std():.1f}")
    print(f"Low Dose  - Mean: {low_data.mean():.1f}, Std: {low_data.std():.1f}")
    print(f"Noise Increase: {low_data.std()/full_data.std():.2f}x")
    
    print(f"\nWHAT YOU'RE SEEING:")
    print("- Each image is a 'projection' = X-ray measurements at one angle")
    print("- Horizontal axis = detector channels (across patient)")
    print("- Vertical axis = detector rows (along patient length)")
    print("- Bright areas = less X-ray absorption (air, soft tissue)")
    print("- Dark areas = more X-ray absorption (bone, contrast)")
    print("- Low dose has more noise (graininess) than full dose")

if __name__ == "__main__":
    plot_raw_projections()
