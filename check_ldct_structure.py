#!/usr/bin/env python3
"""
Check LDCT Data Structure - Are these projections or reconstructions?
"""

import os
import pydicom
import numpy as np

def analyze_ldct_structure():
    """Analyze what type of data the LDCT files contain"""
    
    print("ANALYZING LDCT DATA STRUCTURE")
    print("="*80)
    
    # Paths to the data
    full_dose_path = "manifest-1759433792473/LDCT-and-Projection-data/C001/01-31-2022-NA-NA-49153/1.000000-Full Dose Projections-31861"
    low_dose_path = "manifest-1759433792473/LDCT-and-Projection-data/C001/01-31-2022-NA-NA-49153/1.000000-Low Dose Projections-81735"
    
    # Get first file from each folder
    full_files = sorted([f for f in os.listdir(full_dose_path) if f.endswith('.dcm')])
    low_files = sorted([f for f in os.listdir(low_dose_path) if f.endswith('.dcm')])
    
    print(f"Total files - Full Dose: {len(full_files)}, Low Dose: {len(low_files)}")
    
    # Analyze first file from full dose
    if full_files:
        dcm_path = os.path.join(full_dose_path, full_files[0])
        dcm = pydicom.dcmread(dcm_path)
        
        print(f"\nFILE ANALYSIS (Full Dose):")
        print(f"File: {full_files[0]}")
        print(f"File size: {os.path.getsize(dcm_path) / 1024:.1f} KB")
        
        # Key DICOM fields that tell us what this is
        print(f"\nDICOM HEADER ANALYSIS:")
        print(f"- Modality: {getattr(dcm, 'Modality', 'Unknown')}")
        print(f"- SOP Class UID: {getattr(dcm, 'SOPClassUID', 'Unknown')}")
        print(f"- Image Type: {getattr(dcm, 'ImageType', 'Unknown')}")
        print(f"- Series Description: {getattr(dcm, 'SeriesDescription', 'Unknown')}")
        print(f"- Acquisition Type: {getattr(dcm, 'AcquisitionType', 'Unknown')}")
        
        # Image data analysis
        img = dcm.pixel_array
        print(f"\nIMAGE DATA:")
        print(f"- Image shape: {img.shape}")
        print(f"- Data type: {img.dtype}")
        print(f"- Value range: {img.min()} to {img.max()}")
        print(f"- Mean: {img.mean():.2f}")
        print(f"- Std: {img.std():.2f}")
        
        # Check if this looks like projection data or reconstructed images
        print(f"\nDATA TYPE ANALYSIS:")
        
        # Projection data characteristics:
        # - Usually 1D or 2D sinograms
        # - Values represent X-ray attenuation measurements
        # - Often have specific patterns (sinusoidal for circular objects)
        
        # Reconstructed image characteristics:
        # - 2D cross-sectional images
        # - Values represent tissue density (Hounsfield units)
        # - Show anatomical structures
        
        if len(img.shape) == 2:
            height, width = img.shape
            print(f"- 2D image: {height} x {width} pixels")
            
            # Check aspect ratio - projections often have different ratios
            aspect_ratio = width / height
            print(f"- Aspect ratio: {aspect_ratio:.2f}")
            
            if aspect_ratio > 2 or aspect_ratio < 0.5:
                print("- LIKELY PROJECTION DATA (unusual aspect ratio)")
            elif 400 <= min(height, width) <= 1024 and 0.8 <= aspect_ratio <= 1.2:
                print("- LIKELY RECONSTRUCTED IMAGE (square-ish, typical CT size)")
            else:
                print("- UNCLEAR - need to examine image content")
        
        # Check pixel spacing
        pixel_spacing = getattr(dcm, 'PixelSpacing', None)
        if pixel_spacing:
            print(f"- Pixel spacing: {pixel_spacing} mm")
            print("- HAS PIXEL SPACING → Likely reconstructed image")
        else:
            print("- NO PIXEL SPACING → Likely projection data")
        
        # Check slice thickness
        slice_thickness = getattr(dcm, 'SliceThickness', None)
        if slice_thickness:
            print(f"- Slice thickness: {slice_thickness} mm")
            print("- HAS SLICE THICKNESS → Definitely reconstructed image")
        else:
            print("- NO SLICE THICKNESS → Likely projection data")
        
        # Final determination
        print(f"\nCONCLUSION:")
        if slice_thickness or pixel_spacing:
            print("🏥 These are RECONSTRUCTED CT IMAGES")
            print("   - Despite being named 'Projections', these are processed images")
            print("   - They have spatial calibration (pixel spacing/slice thickness)")
            print("   - Suitable for image-based denoising research")
        else:
            print("📊 These are RAW PROJECTION DATA")
            print("   - True sinogram/projection data from CT scanner")
            print("   - Would need reconstruction to create images")
            print("   - Suitable for projection-domain denoising research")

if __name__ == "__main__":
    analyze_ldct_structure()
