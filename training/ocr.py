import os
import cv2
import easyocr

# Path to the folder containing images
IMAGE_FOLDER = 'training/data/UC3M-LP-yolo/OCR/images/testing_folder'
OUTPUT_FOLDER = 'training/data/UC3M-LP-yolo/OCR/images/processed'

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def preprocess_image(image_path, output_path):
    """
    Preprocess the image by applying filters and save the processed image.
    """
    # Read the image
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        print(f"Error reading image: {image_path}")
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Apply adaptive thresholding
    processed = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # Save the processed image
    cv2.imwrite(output_path, processed)
    return processed

def perform_ocr(image_path):
    """
    Perform OCR on the given image using EasyOCR.
    """
    reader = easyocr.Reader(['en'])
    result = reader.readtext(image_path)
    return result

def main():
    # Iterate through all images in the folder
    for filename in os.listdir(IMAGE_FOLDER):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(IMAGE_FOLDER, filename)
            output_path = os.path.join(OUTPUT_FOLDER, filename)

            # Preprocess the image
            processed_image = preprocess_image(image_path, output_path)
            if processed_image is None:
                continue

            # Perform OCR
            ocr_results = perform_ocr(output_path)

            # Print the OCR results
            print(f"Results for {filename}:")
            for (bbox, text, confidence) in ocr_results:
                print(f"Text: {text}, Confidence: {confidence}")

if __name__ == "__main__":
    main()