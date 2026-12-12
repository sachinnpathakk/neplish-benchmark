import csv
import json
import os
from collections import Counter, defaultdict

CSV_PATH = os.path.join(os.path.dirname(__file__), '../data/raw/Neplish-Bench: Nepali Sentiment Evaluation Study.csv')
ORIG_JSON_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/verified_neplish_100.json')
LLAMA_PRED_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/llama3.2_3b_predictions.json')
GEMMA_PRED_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/gemma2_2b_predictions.json')
CLEAN5_OUT_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/neplish_bench_clean5.json')

def normalize_label(raw):
    r = raw.strip().lower()
    if 'positive' in r: return 'positive'
    if 'negative' in r: return 'negative'
    if 'neutral' in r: return 'neutral'
    return 'unknown'

def fleiss_kappa(ratings_matrix, categories=['positive', 'neutral', 'negative']):
    N = len(ratings_matrix)
    n = len(ratings_matrix[0])
    k = len(categories)
    counts = [[Counter(row).get(cat, 0) for cat in categories] for row in ratings_matrix]
    P_i_list = [sum(c * (c - 1) for c in row_counts) / (n * (n - 1)) for row_counts in counts]
    P_bar = sum(P_i_list) / N
    total_ratings = N * n
    p_j = [sum(row_counts[j] for row_counts in counts) / total_ratings for j in range(k)]
    P_e = sum(p ** 2 for p in p_j)
    kappa = (P_bar - P_e) / (1.0 - P_e) if (1.0 - P_e) > 0 else 0.0
    return kappa, P_bar, P_e, p_j

def calculate_macro_f1(y_true, y_pred, labels=['positive', 'negative', 'neutral']):
    f1_scores = []
    for label in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != label and yp == label)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp != label)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores)

def analyze_clean_5():
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    with open(ORIG_JSON_PATH, 'r', encoding='utf-8') as f:
        orig_data = json.load(f)

    # Remove Rater 4 (rows[4]) -> Remaining 5 raters: rows[1], rows[2], rows[3], rows[5], rows[6]
    clean_raters = [
        ("Rater_1", rows[1]),
        ("Rater_2", rows[2]),
        ("Rater_3", rows[3]),
        ("Rater_5", rows[5]),
        ("Rater_6", rows[6])
    ]

    print("=" * 75)
    print("  CLEANED 5-ANNOTATOR REVIEW (RATER 4 REMOVED AS SPAMMER OUTLIER)")
    print("=" * 75)
    for name, r in clean_raters:
        c = Counter([normalize_label(v) for v in r[2:]])
        print(f"• {name}: Pos={c['positive']:<2} | Neu={c['neutral']:<2} | Neg={c['negative']:<2}")

    # Build 5-rater matrix
    matrix_5 = []
    for q in range(100):
        matrix_5.append([normalize_label(r[q+2]) for _, r in clean_raters])

    kappa, p_bar, p_e, p_j = fleiss_kappa(matrix_5)
    print(f"\n>> FLEISS' KAPPA (5 Clean Raters): {kappa:.4f}")
    print(f">> Observed Agreement (P̄):        {p_bar * 100:.2f}%")
    print(f">> Expected by Chance (Pₑ):        {p_e * 100:.2f}%")
    print(f">> Class Balance (500 votes):      Pos={p_j[0]*100:.1f}%, Neu={p_j[1]*100:.1f}%, Neg={p_j[2]*100:.1f}%\n")

    unanimous_5 = 0
    super_4 = 0
    maj_3 = 0
    split_221 = 0

    clean5_dataset = []
    author_disagreements = []

    for q, (item, votes) in enumerate(zip(orig_data, matrix_5)):
        c = Counter(votes).most_common()
        top_lbl, top_cnt = c[0]

        if top_cnt == 5: unanimous_5 += 1
        elif top_cnt == 4: super_4 += 1
        elif top_cnt == 3: maj_3 += 1
        else: split_221 += 1

        is_tie = len(c) > 1 and c[0][1] == c[1][1]
        if is_tie:
            final_lbl = item['sentiment'] # Tie adjudicated by lead author
        else:
            final_lbl = top_lbl

        if final_lbl != item['sentiment']:
            author_disagreements.append((item, dict(c), final_lbl))

        entry = dict(item)
        entry['author_label'] = item['sentiment']
        entry['clean5_consensus_label'] = final_lbl
        entry['clean5_votes'] = dict(c)
        entry['is_tie'] = is_tie
        clean5_dataset.append(entry)

    with open(CLEAN5_OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(clean5_dataset, f, indent=2, ensure_ascii=False)

    print("--- 5-FRIEND AGREEMENT DISTRIBUTION ---")
    print(f"• Unanimous (5/5 agree):        {unanimous_5} sentences")
    print(f"• Supermajority (4/5 agree):    {super_4} sentences")
    print(f"• Simple Majority (3/5 agree):  {maj_3} sentences")
    print(f"• 3-Way Split (2-2-1 tie):      {split_221} sentences")
    print(f"• Author vs 5-Friend Match:     {100 - len(author_disagreements)}/100 ({100 - len(author_disagreements)}%)\n")

    print("--- WHERE DID YOUR 5 FRIENDS DISAGREE WITH YOUR INITIAL LABEL? ---")
    print(f"Total Disagreements: {len(author_disagreements)} / 100")
    for idx, (it, v_dict, f_lbl) in enumerate(author_disagreements[:10], 1):
        print(f"  [{idx}] {it['id']} ({it['domain']}): \"{it['text']}\"")
        print(f"      Your Label: {it['sentiment'].upper()} | 5-Friend Vote: {v_dict} --> Friends Picked: {f_lbl.upper()}")

    # Compare AI Models on Clean 5-Friend Consensus
    print("\n" + "=" * 75)
    print("  AI MODEL PERFORMANCE AGAINST CLEAN 5-FRIEND CONSENSUS")
    print("=" * 75)

    y_true_5 = [d['clean5_consensus_label'] for d in clean5_dataset]

    for name, ppath in [("Meta LLaMA-3.2-3B", LLAMA_PRED_PATH), ("Google Gemma-2-2B", GEMMA_PRED_PATH)]:
        with open(ppath, 'r', encoding='utf-8') as f:
            preds = json.load(f)
        yp = [p['model_prediction'] for p in preds]
        acc = sum(1 for a, b in zip(y_true_5, yp) if a == b) / 100
        mf1 = calculate_macro_f1(y_true_5, yp)
        print(f"\n>> {name.upper()}: Overall Acc = {acc*100:.2f}% | Macro F1 = {mf1:.4f}")
        print(f"   {'Domain':<20} | {'Accuracy':<10} | {'Macro F1':<10}")
        print("   " + "-" * 45)
        by_dom = defaultdict(list)
        for d, pred_lbl in zip(clean5_dataset, yp):
            by_dom[d['domain']].append((d['clean5_consensus_label'], pred_lbl))
        for dom in ['casual_chat', 'ecommerce', 'customer_support', 'formal_civic']:
            pairs = by_dom[dom]
            d_yt = [x[0] for x in pairs]
            d_yp = [x[1] for x in pairs]
            d_acc = sum(1 for a, b in pairs if a == b) / len(pairs)
            d_mf1 = calculate_macro_f1(d_yt, d_yp)
            print(f"   {dom:<20} | {d_acc*100:>6.2f}%   | {d_mf1:>8.4f}")

if __name__ == '__main__':
    analyze_clean_5()
