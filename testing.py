from ultralytics import YOLO
import cv2

license_plate_detector = YOLO('./models/best.pt')

license_plates = license_plate_detector('./training/data/UC3M-LP-yolo/LP/images/train/00019.jpg')[0]

for license_plate in license_plates.boxes.data.tolist():
    x1, y1, x2, y2, score, class_id = license_plate

    # crop license plate
    license_plate_crop = frame[int(y1):int(y2), int(x1): int(x2), :]

    # process license plate
    license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
    _, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)

    # read license plate number
    license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)
    print(license_plate_text)
