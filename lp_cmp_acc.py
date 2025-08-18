import os

IMG_DIR = os.path.join(os.getcwd(), './training/data/UC3M-LP-yolo/OCR/images/val/')
OUTPUT_DIR = os.path.join(os.getcwd(), './val_test')

# images of motorcyle 
preds = [x for x in os.listdir(OUTPUT_DIR)]

def get_pred_vals(filename):
    lp = []
    with open(filename, 'r') as file:
        for line in file:
            # PRAZNI LINII NE RACUNAM DALI TAKA DA OSTANE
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
    total = 0
    correct = 0
    for pred in preds:
        lp_pred = get_pred_vals(os.path.join(OUTPUT_DIR, pred))
        lp_real, found_bad = get_real_vals(pred)

        if found_bad:
            continue

        print(lp_real)
        for lp in lp_pred:
            total += 1
            if lp in lp_real:
                correct += 1

    print(f'{correct/total * 100}%') 
