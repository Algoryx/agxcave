#!/usr/bin/env python3
"""
Debug script to check if camera frames are changing between steps.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def compare_frames():
    # Load the dataset  
    dataset_path = Path("datasets/sb3_fixed_camera/data/chunk-000/episode_000000.parquet")
    df = pd.read_parquet(dataset_path)
    
    print(f"Total frames in dataset: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Get the first and 10th camera frames
    first_frame = df.iloc[0]['observation.images.front_camera']
    tenth_frame = df.iloc[9]['observation.images.front_camera']  # 10th frame (0-indexed)
    
    print(f"First frame type: {type(first_frame)}")
    print(f"Tenth frame type: {type(tenth_frame)}")
    
    # Check if they're identical
    if isinstance(first_frame, dict) and isinstance(tenth_frame, dict):
        print(f"First frame keys: {first_frame.keys()}")
        print(f"Tenth frame keys: {tenth_frame.keys()}")
        
        # Compare if they're the same dictionary content
        if first_frame == tenth_frame:
            print("❌ FRAMES ARE IDENTICAL - Same image reused!")
        else:
            print("✅ FRAMES ARE DIFFERENT - Camera is updating!")
            
        # If they have 'bytes' key, compare the actual image data
        if 'bytes' in first_frame and 'bytes' in tenth_frame:
            first_bytes = first_frame['bytes']
            tenth_bytes = tenth_frame['bytes']
            
            if first_bytes == tenth_bytes:
                print("❌ IMAGE BYTES ARE IDENTICAL - Same image data!")
            else:
                print("✅ IMAGE BYTES ARE DIFFERENT - Different image data!")
                print(f"First frame bytes length: {len(first_bytes) if first_bytes else 0}")
                print(f"Tenth frame bytes length: {len(tenth_bytes) if tenth_bytes else 0}")
    
    # Check a few more frames to be sure
    print("\nChecking frames 1, 5, 10, 20, 50...")
    frames_to_check = [0, 4, 9, 19, 49] if len(df) > 50 else [0, min(4, len(df)-1), min(9, len(df)-1)]
    
    for i, idx in enumerate(frames_to_check):
        if idx < len(df):
            frame = df.iloc[idx]['observation.images.front_camera']
            print(f"Frame {idx+1}: Type {type(frame)}, Keys: {list(frame.keys()) if isinstance(frame, dict) else 'N/A'}")
            
            if i > 0 and isinstance(frame, dict) and isinstance(frames_to_check[0], dict):
                prev_frame = df.iloc[frames_to_check[0]]['observation.images.front_camera']
                if frame == prev_frame:
                    print(f"  ❌ Frame {idx+1} is identical to frame 1")
                else:
                    print(f"  ✅ Frame {idx+1} is different from frame 1")

if __name__ == "__main__":
    compare_frames()