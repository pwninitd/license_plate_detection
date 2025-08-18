import os, difflib

IMG_DIR = os.path.join(os.getcwd(), './training/data/UC3M-LP-yolo/OCR/images/val/')
OUTPUT_DIR = os.path.join(os.getcwd(), './val_test')

def plate_similarity(pred, gt):
    return difflib.SequenceMatcher(None, pred, gt).ratio()

def get_pred_vals(filename):
    lp = []
    with open(filename, 'r') as file:
        for line in file:
            line = line.replace('\n', '')
            if len(line) != 0:
                lp.append(line.replace('\n', ''))

    return lp

def get_real_vals(img_id):
    lp_real = [x for x in os.listdir(IMG_DIR) if x.startswith(img_id)]
    found_bad = False

    for i, v in enumerate(lp_real):
        v = v.split('_')
        v = v[1].split('-')

        # Skip license plates of motorcycles
        if v[0].startswith('B') or v[0].startswith('C'):
            found_bad = True

        v[1] = v[1].replace('.jpg', '').replace('*', '')
        lp_real[i] = v[1]

    return (lp_real, found_bad)
        

if __name__ == '__main__':
    preds = [x for x in os.listdir(OUTPUT_DIR)]
    #preds = ['01942']
    total = 0
    correct = 0
    for pred in preds:
        lp_pred = get_pred_vals(os.path.join(OUTPUT_DIR, pred))
        lp_real, found_bad = get_real_vals(pred)

        if found_bad:
            continue

        '''
        Handle few edge cases:
        -If more plates found then there are
        -If less plates found then there are
        -If string it found is bigger than the license plate
        -If string it found is smaller than the licese plate
        '''
        print('='*100)
        if len(lp_pred) > len(lp_real):
            print(f'OOUR MODEL MADE UP LICENSE PLATES - {pred}')
            print('-'* 50)
        elif len(lp_pred) < len(lp_real):
            print(f'OUR MODEL COULDNT FIND LICENSE PLATES - {pred}')

        for lp in lp_pred:
            for lp_ground in lp_real:
                print(plate_similarity(lp, lp_ground))
            if len(lp) != 5:
                if len(lp) > 5:
                    print(f'IT HAS MORE CHARS - {pred}')
                else:
                    print(f'IT HAS LESS CHARS - {pred}')






    print(f'{correct/total * 100}%') 
