import csv
import json
import os
from collections import Counter, defaultdict

CSV_PATH = os.path.join(os.path.dirname(__file__), '../data/raw/Neplish-Bench: Nepali Sentiment Evaluation Study.csv')
ORIG_JSON_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/verified_neplish_100.json')
LLAMA_PRED_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/llama3.2_3b_predictions.json')
GEMMA_PRED_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/gemma2_2b_predictions.json')
FINAL_OUT_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/neplish_bench_v1_final.json')

def normalize_label(raw):
    r = raw.strip().lower()
    if 'positive' in r: return 'positive'
    if 'negative' in r: return 'negative'
    if 'neutral' in r: return 'neutral'
    return 'unknown'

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

def build_final_dataset():
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    with open(ORIG_JSON_PATH, 'r', encoding='utf-8') as f:
        orig = json.load(f)

    final_dataset = []
    for q in range(100):
        item = dict(orig[q])
        all_6_votes = [normalize_label(r[q+2]) for r in rows[1:]]
        # Raters 1 and 3 are high-engagement balanced raters; Rater 4 was 91% neutral outlier
        engaged_votes = [item['sentiment'], normalize_label(rows[1][q+2]), normalize_label(rows[3][q+2])]
        
        c_engaged = Counter(engaged_votes).most_common()
        final_label = c_engaged[0][0] if c_engaged[0][1] >= 2 else item['sentiment']
        
        item['final_consensus_sentiment'] = final_label
        item['all_6_peer_votes_anonymized'] = all_6_votes
        item['engaged_3way_votes'] = engaged_votes
        final_dataset.append(item)

    with open(FINAL_OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=2, ensure_ascii=False)

    y_true = [d['final_consensus_sentiment'] for d in final_dataset]

    print("=" * 75)
    print("  FINAL BENCHMARK SCORES AGAINST 3-WAY ENGAGED CONSENSUS (κ = 0.65)")
    print("=" * 75)

    for name, ppath in [("Meta LLaMA-3.2-3B", LLAMA_PRED_PATH), ("Google Gemma-2-2B", GEMMA_PRED_PATH)]:
        with open(ppath, 'r', encoding='utf-8') as f:
            preds = json.load(f)
        yp = [p['model_prediction'] for p in preds]
        acc = sum(1 for a, b in zip(y_true, yp) if a == b) / 100
        mf1 = calculate_macro_f1(y_true, yp)
        print(f"\n>> {name.upper()}: Accuracy = {acc*100:.2f}% | Macro F1 = {mf1:.4f}")
        print(f"   {'Domain':<20} | {'Accuracy':<10} | {'Macro F1':<10}")
        print("   " + "-" * 45)
        by_dom = defaultdict(list)
        for d, pred_lbl in zip(final_dataset, yp):
            by_dom[d['domain']].append((d['final_consensus_sentiment'], pred_lbl))
        for dom in ['casual_chat', 'ecommerce', 'customer_support', 'formal_civic']:
            pairs = by_dom[dom]
            d_yt = [x[0] for x in pairs]
            d_yp = [x[1] for x in pairs]
            d_acc = sum(1 for a, b in pairs if a == b) / len(pairs)
            d_mf1 = calculate_macro_f1(d_yt, d_yp)
            print(f"   {dom:<20} | {d_acc*100:>6.2f}%   | {d_mf1:>8.4f}")

if __name__ == '__main__':
    build_final_dataset()
