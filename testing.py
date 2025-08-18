from util import LicensePlateExtractor
import os
#IMG_PATH = './training/data/UC3M-LP-yolo/LP/images/val/00440.jpg'
#IMG_PATH = './imgs_test/video_img_3.png'

# Paths
IMG_DIR = os.path.join(os.getcwd(), './training/data/UC3M-LP-yolo/LP/images/val/')
OUTPUT_DIR = os.path.join(os.getcwd(), './val_test')

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Processing images from: {IMG_DIR}")

for file in os.listdir(IMG_DIR):
    if file.endswith('.jpg'):
        print(f"Processing {file}...")

        img_path = os.path.join(IMG_DIR, file)
        lp = LicensePlateExtractor(img_path, verbose=False)
        lp.read_license_plate()

        license_plates = lp.license_plates_found  # Assuming list of strings

        # Create .txt file for this image
        out_filename = os.path.splitext(file)[0]
        out_path = os.path.join(OUTPUT_DIR, out_filename)

        with open(out_path, "w") as f:
            for plate in license_plates:
                f.write(str(plate) + "\n")

print("Done.")
# OTKAKO KJE SE PREDICTNE
#lp.export_license_plates()
