# char_eval_from_your_struct.py
import os
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Optional
from scipy.optimize import linear_sum_assignment

IMG_DIR = os.path.join(os.getcwd(), './training/data/UC3M-LP-yolo/OCR/images/val/')
OUTPUT_DIR = os.path.join(os.getcwd(), './val_test')

def get_pred_vals(filename: str) -> List[str]:
    """Read predicted plate strings from a file (non-empty lines)."""
    lp = []
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            if len(line) != 0:
                lp.append(line)
    return lp

def get_real_vals(img_id: str) -> Tuple[List[str], bool]:
    """
    Find ground-truth plates for image id (same logic you had).
    Returns (list_of_plate_strings, found_bad_flag)
    """
    lp_real = [x for x in os.listdir(IMG_DIR) if x.startswith(img_id)]
    found_bad = False

    for i, v in enumerate(lp_real):
        parts = v.split('_')
        if len(parts) < 2:
            # unexpected filename format; skip this entry as "bad"
            found_bad = True
            continue
        v = parts[1].split('-')
        # Skip license plates of motorcycles
        if v[0].startswith('B') or v[0].startswith('C') or v[0].startswith('D') or v[0].startswith('E'):
            found_bad = True

        # keep the second part as your ground truth plate string
        plate = v[1].replace('.jpg', '').replace('*', '')
        lp_real[i] = plate

    return (lp_real, found_bad)

def levenshtein_distance(a: str, b: str) -> int:
    """Return Levenshtein edit distance between a and b (classic DP)."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1,        # deletion
                         cur[j - 1] + 1,    # insertion
                         prev[j - 1] + cost) # substitution/match
        prev = cur
    return prev[n]

def align_ref_hyp(ref: str, hyp: str) -> List[Tuple[Optional[str], Optional[str]]]:
    """
    Return alignment as list of (ref_char_or_None, hyp_char_or_None).
    None indicates insertion (ref None) or deletion (hyp None).
    Works for empty strings as well.
    """
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost_sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # deletion
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost_sub # match/sub
            )

    i, j = m, n
    alignment = []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost_sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost_sub:
                alignment.append((ref[i - 1], hyp[j - 1]))
                i -= 1; j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment.append((ref[i - 1], None))
            i -= 1
            continue
        if j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            alignment.append((None, hyp[j - 1]))
            j -= 1
            continue
        # fallback (should not happen)
        break
    alignment.reverse()
    return alignment

def normalize_plate(s: str) -> str:
    """Basic normalization: uppercase and strip spaces. Adjust if needed."""
    return ''.join(ch for ch in s.strip().upper() if not ch.isspace())

def match_gt_preds_optimal(gt_list: List[str], pred_list: List[str]) -> List[Tuple[str, str]]:
    """
    Returns list of (gt, pred) pairs after 1-to-1 matching.
    If a gt is matched to '' -> deletion (no pred).
    If a pred is matched to '' -> insertion (no gt).
    Uses Hungarian/min-cost matching if scipy available, otherwise greedy fallback.
    """
    # quick cases
    if len(gt_list) == 0 and len(pred_list) == 0:
        return []
    if len(gt_list) == 0:
        return [('', p) for p in pred_list]
    if len(pred_list) == 0:
        return [(g, '') for g in gt_list]

    ng = len(gt_list)
    npred = len(pred_list)
    n = max(ng, npred)

    # build n x n cost matrix
    cost = [[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i < ng and j < npred:
                cost[i][j] = levenshtein_distance(gt_list[i], pred_list[j])
            elif i < ng and j >= npred:
                # match GT i to dummy prediction -> deletion cost (delete all chars in gt)
                cost[i][j] = len(gt_list[i])
            elif i >= ng and j < npred:
                # match dummy GT to prediction j -> insertion cost (insert all chars of pred)
                cost[i][j] = len(pred_list[j])
            else:
                cost[i][j] = 0  # dummy-dummy

    assignments: List[Tuple[str, str]] = []

    row_ind, col_ind = linear_sum_assignment(cost)
    for r, c in zip(row_ind, col_ind):
        if r < ng and c < npred:
            assignments.append((gt_list[r], pred_list[c]))
        elif r < ng and c >= npred:
            assignments.append((gt_list[r], ''))  # deletion
        elif r >= ng and c < npred:
            assignments.append(('', pred_list[c]))  # insertion

    return assignments

def evaluate_from_dirs(img_dir=IMG_DIR, output_dir=OUTPUT_DIR, verbose=True) -> Dict:
    """
    Walk through files in output_dir (each file contains predicted plates for one image),
    find corresponding ground-truth plates in img_dir (by filename starting with the same id),
    perform matching (optimal if available), and compute character metrics.
    """
    preds_files = [x for x in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, x))]
    total_preds_count = 0
    correct_plate_exact = 0

    refs_all = []
    hyps_all = []

    for pred_file in preds_files:
        pred_path = os.path.join(output_dir, pred_file)
        lp_pred = get_pred_vals(pred_path)
        lp_real, found_bad = get_real_vals(pred_file)

        # preserve original plate-level behaviour (skip if flagged)
        if found_bad:
            if verbose:
                print(f"Skipping (motorcycle / bad format): {pred_file}")
            continue

        # normalize
        lp_pred_norm = [normalize_plate(x) for x in lp_pred]
        lp_real_norm = [normalize_plate(x) for x in lp_real]

        # plate-level exact matches counting (same behaviour as your original code)
        for p in lp_pred_norm:
            total_preds_count += 1
            if p in lp_real_norm:
                correct_plate_exact += 1

        # Optimal per-image matching (Hungarian if available, else greedy fallback)
        pairs = match_gt_preds_optimal(lp_real_norm, lp_pred_norm)
        for gt_matched, pred_matched in pairs:
            refs_all.append(gt_matched)
            hyps_all.append(pred_matched)

    # If nothing to evaluate
    if len(refs_all) == 0 and total_preds_count == 0:
        print("No data found to evaluate.")
        return {}

    # Use the alignment-based evaluator to compute CER, per-char confusion etc.
    eval_result = evaluate_char_accuracy(refs_all, hyps_all, verbose=verbose)

    # plate-level exact match percentage
    plate_exact_pct = (correct_plate_exact / total_preds_count * 100) if total_preds_count > 0 else None

    eval_result['plate_exact_pct'] = plate_exact_pct
    eval_result['total_predictions'] = total_preds_count
    eval_result['total_pairs_aligned'] = len(refs_all)

    # per-position accuracy (only same-length pairs)
    eval_result['per_position_accuracy'] = per_position_accuracy(refs_all, hyps_all)

    # print summary
    if verbose:
        def fmt3(x):
            return "N/A" if x is None else f"{x:.3f}"

        print("====== Summary ======")
        if plate_exact_pct is not None:
            print(f"Plate exact-match accuracy (pred in GT): {fmt3(plate_exact_pct)}% ({correct_plate_exact}/{total_preds_count})")
        print(f"{'Total reference characters:':40s}{eval_result['total_ref_chars']:>10}")
        print(f"{'Char accuracy (matches / ref):':40s}{fmt3(eval_result['char_accuracy']):>10}")
        print(f"{'CER (S+D+I / ref):':40s}{fmt3(eval_result['CER']):>10}")
        print()
        print("Per-character metrics:")
        header = f"{'Char':>4}  {'TP':>6} {'FP':>6} {'FN':>6} {'Support':>8} {'Precision':>10} {'Recall':>10}"
        print(header)
        print("-" * len(header))
        for ch, stats in sorted(eval_result['per_char'].items(), key=lambda kv: (-kv[1]['support'], kv[0])):
            tp = stats['TP']
            fp = stats['FP']
            fn = stats['FN']
            support = stats['support']
            prec = fmt3(stats['precision'])
            rec = fmt3(stats['recall'])
            print(f"{ch:>4}  {tp:>6} {fp:>6} {fn:>6} {support:>8} {prec:>10} {rec:>10}")
        print("=====================")

    return eval_result

def evaluate_char_accuracy(refs: List[str], hyps: List[str], verbose=False) -> Dict:
    """
    Evaluate character-level metrics across lists of reference strings and predicted strings.
    refs and hyps may contain empty strings '' to indicate missing side (deletion/insertion).
    Returns a dict with CER, char_accuracy, counts, per-char metrics and a confusion matrix.
    """
    assert len(refs) == len(hyps)
    total_ref_chars = 0
    S = D = I = 0
    matches = 0

    # confusion: ref_char -> predicted_char -> count
    confusion = defaultdict(Counter)
    # counts for per-char TP/FP/FN
    tp = Counter()  # true positives (ref==pred)
    pred_counts = Counter()  # how many times each char predicted (including insertions)
    ref_counts = Counter()   # how many times each ref char appears

    for ref, hyp in zip(refs, hyps):
        # alignment handles empty strings
        alignment = align_ref_hyp(ref, hyp)
        total_ref_chars += len(ref)
        for rch, hch in alignment:
            if rch is None and hch is not None:
                # insertion relative to any ref
                I += 1
                pred_counts[hch] += 1
                confusion["<ins>"][hch] += 1
            elif rch is not None and hch is None:
                # deletion
                D += 1
                ref_counts[rch] += 1
                confusion[rch]["<del>"] += 1
            else:
                # both present (match or substitution)
                ref_counts[rch] += 1
                pred_counts[hch] += 1
                if rch == hch:
                    matches += 1
                    tp[rch] += 1
                    confusion[rch][hch] += 1
                else:
                    S += 1
                    confusion[rch][hch] += 1

    # compute per-character precision/recall
    per_char = {}
    all_chars = set(ref_counts.keys()) | set(pred_counts.keys())
    for c in sorted(all_chars):
        TP = tp[c]
        FP = pred_counts[c] - TP
        FN = ref_counts[c] - TP
        precision = TP / (TP + FP) if (TP + FP) > 0 else None
        recall = TP / (TP + FN) if (TP + FN) > 0 else None
        per_char[c] = {
            "TP": TP, "FP": FP, "FN": FN,
            "precision": precision, "recall": recall,
            "support": ref_counts.get(c, 0)
        }

    CER = (S + D + I) / total_ref_chars if total_ref_chars > 0 else None
    char_accuracy = matches / total_ref_chars if total_ref_chars > 0 else None

    result = {
        "total_ref_chars": total_ref_chars,
        "matches": matches,
        "substitutions": S,
        "deletions": D,
        "insertions": I,
        "CER": CER,
        "char_accuracy": char_accuracy,
        "per_char": per_char,
        "confusion": {k: dict(v) for k, v in confusion.items()}
    }

    if verbose:
        print("Character-level counts -> matches:", matches, "S:", S, "D:", D, "I:", I)
        print("CER:", CER, "char_accuracy:", char_accuracy)

    return result

def per_position_accuracy(refs: List[str], hyps: List[str]) -> Dict[int, Dict]:
    """
    If plates normally have fixed positions and hyps are same-length as refs,
    compute per-index accuracy. Only considers pairs where len(ref)==len(hyp).
    """
    counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for ref, hyp in zip(refs, hyps):
        if len(ref) != len(hyp):
            continue
        for i, (r, h) in enumerate(zip(ref, hyp)):
            counts[i]["total"] += 1
            if r == h:
                counts[i]["correct"] += 1
    out = {}
    for idx, v in counts.items():
        out[idx] = {"correct": v["correct"], "total": v["total"],
                    "accuracy": v["correct"]/v["total"] if v["total"]>0 else None}
    return out

if __name__ == '__main__':
    summary = evaluate_from_dirs()
