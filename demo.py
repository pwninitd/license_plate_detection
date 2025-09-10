from util import LicensePlateExtractor
import os, glob

# Paths
IMG_DIR = os.path.join(os.getcwd(), './training/data/UC3M-LP-yolo/LP/images/val/')
OUTPUT_DIR = os.path.join(os.getcwd(), './val_test')

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
TEST_IMG = os.path.join(IMG_DIR, '00181.jpg')

print(f"Processing images from: {IMG_DIR}")

# Clean up previously exported license plate crops (lp_*.jpg) in project root
project_root = os.path.dirname(os.path.abspath(__file__))
old_crops = glob.glob(os.path.join(project_root, 'lp_*.jpg'))
for f in old_crops:
	try:
		os.remove(f)
	except OSError:
		pass
lp = LicensePlateExtractor(TEST_IMG, verbose=False)
lp.read_license_plate()
lp.export_license_plates()