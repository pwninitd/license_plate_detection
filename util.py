import string
import easyocr

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

def scale_img(path, size):
    """
    Scale image to desired size to be able to do the detection

    Args:
        path: relative or absolute path of image that needs to be transformed
        size: the desired size you want to rescale the image to 

    Output:
        Saves the image rescaled to a tmp path

    TODO: see if you can pass the image object to YOLO
    """

    img = cv2.imread(path)
    img_height, img_width, _ = img.shape

    rescale_factor_lp = size / max(img_height, img_width)
    img_resized = cv2.resize(img, (int(img_width * rescale_factor_lp), int(img_height * rescale_factor_lp)))
    cv2.imwrite(lp_output_path, img_resized)

def read_license_plate(license_plate_crop):
    """
    Read the license plate text from the given cropped image.

    Args:
        license_plate_crop (PIL.Image.Image): Cropped image containing the license plate.

    Returns:
        tuple: Tuple containing the formatted license plate text and its confidence score.
    """

    detections = reader.readtext(license_plate_crop)

    for detection in detections:
        bbox, text, score = detection

        text = text.upper().replace(' ', '')

        if license_complies_format(text):
            return format_license(text), score

    return None, None

