from util import LicensePlateExtractor

IMG_PATH = './training/data/UC3M-LP-yolo/LP/images/val/00440.jpg'
#IMG_PATH = './test.png'

lp = LicensePlateExtractor(IMG_PATH, verbose=False)

lp.read_license_plate()

# OTKAKO KJE SE PREDICTNE
lp.export_license_plates()

# TODO: Nemam poima so drugo kako funkcionalnost da dodaeme
