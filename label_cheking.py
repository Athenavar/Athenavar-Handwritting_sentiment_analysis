import os
import shutil

ROOT       = r'D:\kannada\kannada'
TARGET_DIR = r'D:\kannada_cleaned'
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

def read_label_files(folder, strip_prefix=None):
    """Read all .txt files in a folder and return image->label map."""
    label_map = {}
    for f in os.listdir(folder):
        if f.endswith('.txt'):
            with open(os.path.join(folder, f), 'r', encoding='utf-8') as lf:
                for line in lf:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(None, 1)
                    if len(parts) == 2:
                        img_name, label_text = parts
                        # Strip prefix like 'images/' if present
                        if strip_prefix and img_name.startswith(strip_prefix):
                            img_name = img_name[len(strip_prefix):]
                        label_map[img_name] = label_text
    return label_map

def copy_images(image_folder, label_map, img_out, lbl_out):
    copied   = 0
    labeled  = 0
    no_label = 0
    errors   = 0

    for img_file in os.listdir(image_folder):
        ext = os.path.splitext(img_file)[1].lower()
        if ext not in IMAGE_EXTENSIONS:
            continue

        src_img = os.path.join(image_folder, img_file)
        dst_img = os.path.join(img_out, img_file)

        try:
            shutil.copy2(src_img, dst_img)
            copied += 1
        except Exception as e:
            errors += 1
            continue

        if img_file in label_map:
            stem = os.path.splitext(img_file)[0]
            lbl_file_path = os.path.join(lbl_out, stem + '.txt')
            try:
                with open(lbl_file_path, 'w', encoding='utf-8') as lf:
                    lf.write(label_map[img_file])
                labeled += 1
            except Exception as e:
                errors += 1
        else:
            no_label += 1

    return copied, labeled, no_label, errors

def rebuild_dataset():
    img_out = os.path.join(TARGET_DIR, 'images')
    lbl_out = os.path.join(TARGET_DIR, 'labels')
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    total_copied  = 0
    total_labeled = 0
    total_nolabel = 0
    total_errors  = 0

    # ── DATASET 1: 1_New_Annoatation_Google ──────────────────
    # Structure: batch/image/ + batch/text/
    ds1 = os.path.join(ROOT, '1_New_Annoatation_Google', '01_kannada_word_images')
    if os.path.exists(ds1):
        batches = sorted(os.listdir(ds1))
        print(f"Dataset 1: {len(batches)} batches found")
        for i, batch in enumerate(batches):
            batch_path = os.path.join(ds1, batch)
            if not os.path.isdir(batch_path):
                continue

            print(f"  DS1 batch {i+1}/{len(batches)}: {batch}    ", end='\r')

            image_folder = os.path.join(batch_path, 'image')
            text_folder  = os.path.join(batch_path, 'text')

            if not os.path.exists(image_folder):
                continue

            # DS1 labels have no prefix e.g. '1234_1.jpg  ಇವೆ'
            label_map = read_label_files(text_folder) if os.path.exists(text_folder) else {}
            c, l, n, e = copy_images(image_folder, label_map, img_out, lbl_out)
            total_copied  += c
            total_labeled += l
            total_nolabel += n
            total_errors  += e

        print(f"\n  Dataset 1 done.")

    # ── DATASET 2: 2_New_Manually_Annotated ──────────────────
    # Structure: part/kannada/images/ + part/kannada/gt.txt
    # Labels have 'images/' prefix e.g. 'images/1376646.jpg  ಆದರೆ'
    ds2 = os.path.join(ROOT, '2_New_Manually_Annotated')
    if os.path.exists(ds2):
        parts = sorted(os.listdir(ds2))
        print(f"\nDataset 2: {len(parts)} parts found")
        for i, part in enumerate(parts):
            part_path = os.path.join(ds2, part, 'kannada')
            if not os.path.exists(part_path):
                continue

            print(f"  DS2 part {i+1}/{len(parts)}: {part}    ", end='\r')

            image_folder = os.path.join(part_path, 'images')
            if not os.path.exists(image_folder):
                continue

            # DS2 labels have 'images/' prefix — strip it
            label_map = read_label_files(part_path, strip_prefix='images/')
            c, l, n, e = copy_images(image_folder, label_map, img_out, lbl_out)
            total_copied  += c
            total_labeled += l
            total_nolabel += n
            total_errors  += e

        print(f"\n  Dataset 2 done.")

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  Images copied         : {total_copied}")
    print(f"  Label files created   : {total_labeled}")
    print(f"  Images without label  : {total_nolabel}")
    print(f"  Errors                : {total_errors}")
    print(f"{'='*50}")

    # ── Verification ──────────────────────────────────────────
    images = set(os.path.splitext(f)[0] for f in os.listdir(img_out))
    labels = set(os.path.splitext(f)[0] for f in os.listdir(lbl_out))

    print(f"\n  Perfectly matched pairs : {len(images & labels)}")
    if images == labels:
        print("  VERIFIED: Every image has a matching label!")
    else:
        print(f"  Images missing label    : {len(images - labels)}")
        print(f"  Labels missing image    : {len(labels - images)}")

if __name__ == "__main__":
    rebuild_dataset()