import os
import random

CLEANED_DIR = r'D:\kannada_cleaned'

def verify_label_matching():
    img_path = os.path.join(CLEANED_DIR, 'images')
    lbl_path = os.path.join(CLEANED_DIR, 'labels')

    all_images = sorted([f for f in os.listdir(img_path) 
                         if f.lower().endswith(('.jpg','.jpeg','.png'))])
    
    total      = len(all_images)
    matched    = 0
    missing    = 0
    mismatched = 0

    # Check ALL files
    for img_file in all_images:
        stem     = os.path.splitext(img_file)[0]
        lbl_file = os.path.join(lbl_path, stem + '.txt')

        if not os.path.exists(lbl_file):
            missing += 1
        else:
            matched += 1

    # Show 20 RANDOM samples so you can visually verify
    print("=" * 55)
    print("  RANDOM SAMPLE CHECK (20 pairs)")
    print("=" * 55)

    sample = random.sample(all_images, min(20, total))
    for img_file in sample:
        stem     = os.path.splitext(img_file)[0]
        lbl_file = os.path.join(lbl_path, stem + '.txt')

        if os.path.exists(lbl_file):
            with open(lbl_file, 'r', encoding='utf-8') as f:
                label = f.read().strip()
            # Write to file to avoid terminal encoding issues
        else:
            label = "MISSING"

        print(f"  {img_file:<25} ->  {label}")

    print("=" * 55)
    print(f"  Total images   : {total}")
    print(f"  Matched        : {matched}")
    print(f"  Missing labels : {missing}")
    print("=" * 55)

if __name__ == "__main__":
    # Write output to file to handle Kannada characters
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    verify_label_matching()