from ultralytics import YOLO
import numpy as np
import cv2, json, os
import random

class LicensePlateExtractor:
    def __init__(self, image_or_path, verbose = False ):

        if isinstance(image_or_path, str):
            if os.path.isfile(image_or_path):
                self.img = self.scale_img(cv2.imread(image_or_path), 1280)
            else:
                raise ValueError("Expected a valid file path or file does not exist")
        elif isinstance(image_or_path, np.ndarray):
            self.img = self.scale_img(image_or_path, 1280)
        else:
            raise ValueError("Expected a file path or a file-like object")

        #self.augment_hsv()

        # TODO: Da se trgne verbose outputot na YOLO, nesto probuvav ama ne raboti
        if verbose == False:
            os.environ['YOLO_VERBOSE'] = 'False'

        self.lp_extractor = YOLO('./models/lp.pt', verbose=verbose)
        self.char_extractor = YOLO('./models/ocr.pt', verbose=verbose)

        self.license_plates_imgs = []
        self.license_plates_found = []

    def mild_unsharp(self, img_bgr, amount=0.25, radius=0.6):
        """
        Very light, brightness-preserving sharpen for model input.
        - No resizing, no contrast changes, no denoise.
        - amount: 0.15–0.35 is usually safe.
        - radius: 0.5–1.0 (Gaussian sigma).

        Returns BGR image (same dtype as input).
        """
        # work in float32 to avoid rounding during math
        f = img_bgr.astype(np.float32)
        blur = cv2.GaussianBlur(f, (0, 0), sigmaX=radius, sigmaY=radius)

        # (1+amount)*img - amount*blur keeps kernel sum == 1 (no global brightness shift)
        sharp = (1.0 + amount) * f - amount * blur
        sharp = np.clip(sharp, 0, 255).astype(img_bgr.dtype)
        return sharp

    def read_license_plate(self):
        '''
        Reads all the license plate there are and prints the to stdout
        '''
        license_plates = self.find_license_plates()

        for license_plate in license_plates.boxes.data.tolist():
            found_chars = self.find_chars(license_plate)
            found_sorted = sorted([(i['name'], i['box']['x1']) for i in json.loads(found_chars.to_json())], key=lambda lp: lp[1])
            self.license_plates_found.append(''.join([i[0] for i in found_sorted]))
        
        print('LICENSE PLATES FOUND IN IMAGE ARE: ')
        for i in self.license_plates_found:
            print(i)

    def augment_hsv(self, hgain=0.5, sgain=0.5, vgain=0.5):
        if hgain or sgain or vgain:
            dtype = self.img.dtype  # uint8

            r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain]  # random gains
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x + r[0] * 180) % 180).astype(dtype)
            lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(dtype)
            lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(dtype)
            lut_sat[0] = 0  # prevent pure white changing color, introduced in 8.3.79

            hue, sat, val = cv2.split(cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV))
            im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=self.img)  # no return needed

    def find_license_plates(self):
        '''
        Predict the position of the license plates

        Output:
            ultralytics.engine.results.Results: prediction of where is the location of the license plates
        '''
        pred = self.lp_extractor.predict(self.img)
        for r in pred:
            r.save(f'test_{random.randint(0,10000)}.jpg')
        return pred[0]

    def save_char_boxes(self, result, out_path_prefix="char_boxes"):
        """Save only bounding boxes (no confidence text) for character detections.
        Args:
            result: a single ultralytics Results object from char_extractor.predict
            out_path_prefix: prefix for saved annotated image filename
        Behaviour:
            - Draws rectangle for each box (green) without any label text
            - Saves one combined annotated plate image (not each char separately)
        Returns path to saved image.
        """
        if not hasattr(result, 'orig_img'):
            return None
        img = result.orig_img.copy()
        # boxes: (N,6) -> x1,y1,x2,y2,score,class
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes.data.tolist():
                x1, y1, x2, y2, score, cls_id = box
                p1 = (int(x1), int(y1))
                p2 = (int(x2), int(y2))
                cv2.rectangle(img, p1, p2, (0,255,0), 2)
        fname = f"{out_path_prefix}_{random.randint(0,10000)}.jpg"
        cv2.imwrite(fname, img)
        return fname

    def find_chars(self, license_plate):
        '''
        Finds all the characters in a license plate
        Args:
            license_plate (ultralytics.engine.results.Results): the results from the prediction of hte lp_extractor

        Output:
            ultralytics.engine.results.Results: predict on license plate to find all chars that it can
        '''

        license_plate_img = self.crop_license_plate(license_plate)
        h, w = license_plate_img.shape[:2]

        license_plate_img_scaled = self.scale_img(license_plate_img, 160)

        if w < 160:
            license_plate_img_scaled = self.mild_unsharp(license_plate_img_scaled, amount=0.22, radius=0.6)

        self.license_plates_imgs.append(license_plate_img_scaled)
        pred = self.char_extractor.predict(license_plate_img_scaled)
        for r in pred:
            self.save_char_boxes(r, out_path_prefix="char_boxes")
        return pred[0]

    def crop_license_plate(self, license_plate):
        '''
        Crops the license plate from original image and stores the images for later extraction

        Args:
            license_plate (ultralytics.engine.results.Results): the results from the prediction of hte lp_extractor

        Output:
            image: cropped image of the license plate
        '''
        
        x1, y1, x2, y2, score, class_id = license_plate
        return self.img[int(y1):int(y2), int(x1):int(x2), :]
    
    def scale_img(self, img, size):
        '''
        Scale image to desired size to be able to do the detection

        Args:
            img: image that you want to be scaled
            size: the desired size you want to rescale the image to 
    
        Output:
            image: scaled to the size you want
        '''

        img_height, img_width, _ = img.shape

        rescale_factor_lp = size / max(img_height, img_width)
        img_resized = cv2.resize(img, (int(img_width * rescale_factor_lp), int(img_height * rescale_factor_lp)))
        return img_resized

    def export_license_plates(self, path=os.path.dirname(os.path.abspath(__file__))):
        '''
        Exports the license plates as images
        '''

        for index, img in enumerate(self.license_plates_imgs):
            cv2.imwrite(os.path.join(path, f'lp_{random.randint(0,10000)}.jpg'), self.scale_img(img, 160))

