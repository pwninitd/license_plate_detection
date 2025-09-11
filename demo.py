from util import LicensePlateExtractor
import os, glob

# Paths
IMG_DIR = os.path.join(os.getcwd(), './training/data/UC3M-LP-yolo/LP/images/val/')
OUTPUT_DIR = os.path.join(os.getcwd(), './val_test')

# Target images to process
TARGET_IMAGES = [
	'00016.jpg',
	'01155.jpg',
	'00915.jpg',
	'00440.jpg'
]

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Processing selected images from: {IMG_DIR}")

# Clean up previously exported artifacts in project root
project_root = os.path.dirname(os.path.abspath(__file__))
cleanup_patterns = [
	'lp_*.jpg',          # license plate crops
	'char_boxes_*.jpg',  # character bounding box visualizations
	'test_*.jpg'         # any variant like test_1.jpg etc.
]
for pattern in cleanup_patterns:
	for f in glob.glob(os.path.join(project_root, pattern)):
		try:
			os.remove(f)
		except OSError:
			pass

for img_name in TARGET_IMAGES:
	img_path = os.path.join(IMG_DIR, img_name)
	if not os.path.isfile(img_path):
		print(f"Skipping missing image: {img_name}")
		continue
	print(f"\n=== Processing {img_name} ===")
	lp = LicensePlateExtractor(img_path, verbose=False)
	lp.read_license_plate()
	lp.export_license_plates()
print("\nDone.")