import os

CLEANED_DIR = r'D:\kannada_cleaned'

def remove_na_pairs():
    img_path = os.path.join(CLEANED_DIR, 'images')
    lbl_path = os.path.join(CLEANED_DIR, 'labels')

    removed = 0
    errors  = 0

    for lbl_file in os.listdir(lbl_path):
        fpath = os.path.join(lbl_path, lbl_file)
        
        with open(fpath, 'r', encoding='utf-8') as f:
            content = f.read().strip()

        if content == 'NA' or content == 'N/A':
            stem = os.path.splitext(lbl_file)[0]

            # Delete label file
            try:
                os.remove(fpath)
            except Exception as e:
                print(f"  [ERROR] Could not delete label {lbl_file}: {e}")
                errors += 1
                continue

            # Delete matching image file
            for ext in ('.jpg', '.jpeg', '.png', '.bmp', '.tiff'):
                img_file = os.path.join(img_path, stem + ext)
                if os.path.exists(img_file):
                    try:
                        os.remove(img_file)
                        removed += 1
                    except Exception as e:
                        print(f"  [ERROR] Could not delete image {stem}{ext}: {e}")
                        errors += 1
                    break

    print(f"\n{'='*50}")
    print(f"  Pairs removed  : {removed}")
    print(f"  Errors         : {errors}")
    print(f"{'='*50}")

    # Final count
    remaining_images = len(os.listdir(img_path))
    remaining_labels = len(os.listdir(lbl_path))
    print(f"\n  Remaining images : {remaining_images}")
    print(f"  Remaining labels : {remaining_labels}")
    if remaining_images == remaining_labels:
        print("  VERIFIED: Dataset is clean and ready for training!")

if __name__ == "__main__":
    remove_na_pairs()