from ultralytics import YOLO
import cv2, json, os

class LicensePlateExtractor:
    def __init__(self, img_path, verbose = False):
        self.img = cv2.imread(img_path)

        # TODO: Da se trgne verbose outputot na YOLO, nesto probuvav ama ne raboti
        if verbose == False:
            os.environ['YOLO_VERBOSE'] = 'False'

        self.lp_extractor = YOLO('./models/lp.pt', verbose=verbose)
        self.char_extractor = YOLO('./models/ocr.pt', verbose=verbose)

        self.license_plates_imgs = []
        self.license_plates_found = []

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

    def find_license_plates(self):
        '''
        Predict the position of the license plates

        Output:
            ultralytics.engine.results.Results: prediction of where is the location of the license plates
        '''

        scaled_img = self.scale_img(self.img, 1280)

        return self.lp_extractor.predict(scaled_img)[0]

    def find_chars(self, license_plate):
        '''
        Finds all the characters in a license plate
        Args:
            license_plate (ultralytics.engine.results.Results): the results from the prediction of hte lp_extractor

        Output:
            ultralytics.engine.results.Results: predict on license plate to find all chars that it can
        '''

        license_plate_img = self.crop_license_plate(license_plate)
        license_plate_img_scaled = self.scale_img(license_plate_img, 160)

        return self.char_extractor.predict(license_plate_img_scaled)[0]

    def crop_license_plate(self, license_plate):
        '''
        Crops the license plate from original image and stores the images for later extraction

        Args:
            license_plate (ultralytics.engine.results.Results): the results from the prediction of hte lp_extractor

        Output:
            image: cropped image of the license plate
        '''
        
        x1, y1, x2, y2, score, class_id = license_plate
        self.license_plates_imgs.append(self.img[int(y1):int(y2), int(x1):int(x2), :])
        return self.license_plates_imgs[-1] 
    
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
            cv2.imwrite(os.path.join(path, f'lp_{index}.jpg'), img)

