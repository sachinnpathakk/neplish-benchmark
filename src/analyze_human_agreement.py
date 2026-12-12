import csv
import json
import os
from collections import Counter, defaultdict

CSV_PATH = os.path.join(os.path.dirname(__file__), '../data/raw/Neplish-Bench: Nepali Sentiment Evaluation Study.csv')
ORIG_JSON_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/verified_neplish_100.json')
LLAMA_PRED_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/llama3.2_3b_predictions.json')
GEMMA_PRED_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/gemma2_2b_predictions.json')
CONSENSUS_OUT_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/neplish_bench_v1_consensus.json')

def normalize_label(raw):
    r = raw.strip().lower()
    if 'positive' in r:
        return 'positive'
    elif 'negative' in r:
        return 'negative'
    elif 'neutral' in r:
        return 'neutral'
    return 'unknown'

def fleiss_kappa(ratings_matrix, categories=['positive', 'neutral', 'negative']):
    """
    Computes Fleiss' Kappa for N items, n raters per item, k categories.
    ratings_matrix: list of lists, where each inner list has n labels for item i.
    """
    N = len(ratings_matrix)
    n = len(ratings_matrix[0])
    k = len(categories)
    
    # Counts n_ij
    counts = []
    for row in ratings_matrix:
        c = Counter(row)
        counts.append([c.get(cat, 0) for cat in categories])
        
    # Observed agreement P_i for each item
    P_i_list = []
    for row_counts in counts:
        sum_sq = sum(cnt * (cnt - 1) for cnt in row_counts)
        P_i = sum_sq / (n * (n - 1))
        P_i_list.append(P_i)
        
    P_bar = sum(P_i_list) / N
    
    # Expected agreement P_e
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
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores)

def analyze():
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        rows = list(csv.reader(f))
        
    headers = rows[0][2:] # 100 question columns
    annotator_rows = rows[1:]
    num_raters = len(annotator_rows)
    num_items = len(headers)
    
    print("=" * 75)
    print(f"  NEPLISH-BENCH: 6-ANNOTATOR INTER-RATER AGREEMENT ANALYSIS")
    print("=" * 75)
    print(f"Independent Human Annotators: {num_raters}")
    print(f"Total Evaluated Sentences:    {num_items}\n")
    
    # Build matrix: item_idx -> list of 6 labels
    ratings_matrix = []
    for q_idx in range(num_items):
        col_idx = q_idx + 2
        item_ratings = [normalize_label(r[col_idx]) for r in annotator_rows]
        ratings_matrix.append(item_ratings)
        
    # Calculate Fleiss' Kappa
    kappa, p_bar, p_e, p_j = fleiss_kappa(ratings_matrix)
    print(f">> FLEISS' KAPPA (κ):         {kappa:.4f}")
    print(f">> Observed Agreement (P̄):    {p_bar * 100:.2f}%")
    print(f">> Chance Agreement (Pₑ):     {p_e * 100:.2f}%")
    print(f">> Class Distribution (600 votes): Pos={p_j[0]*100:.1f}%, Neu={p_j[1]*100:.1f}%, Neg={p_j[2]*100:.1f}%\n")
    
    # Agreement breakdown
    unanimous = 0
    supermajority = 0 # 5/6
    simple_majority = 0 # 4/6
    split_or_tie = 0 # <= 3/6
    
    with open(ORIG_JSON_PATH, 'r', encoding='utf-8') as f:
        orig_data = json.load(f)
        
    consensus_data = []
    ties_list = []
    author_vs_consensus_matches = 0
    
    for idx, (item, r_list) in enumerate(zip(orig_data, ratings_matrix)):
        counts = Counter(r_list)
        most_common = counts.most_common()
        top_label, top_count = most_common[0]
        
        if top_count == 6:
            unanimous += 1
        elif top_count == 5:
            supermajority += 1
        elif top_count == 4:
            simple_majority += 1
        else:
            split_or_tie += 1
            
        # Check for tie (e.g., 3 vs 3, or 2-2-2)
        is_tie = len(most_common) > 1 and most_common[0][1] == most_common[1][1]
        if is_tie:
            # Adjudicate tie using the lead researcher's audited label
            final_label = item['sentiment']
            adjudicated = True
            ties_list.append((item, dict(counts), final_label))
        else:
            final_label = top_label
            adjudicated = False
            
        if final_label == item['sentiment']:
            author_vs_consensus_matches += 1
            
        new_entry = dict(item)
        new_entry['author_initial_label'] = item['sentiment']
        new_entry['sentiment'] = final_label
        new_entry['annotator_votes'] = dict(counts)
        new_entry['agreement_ratio'] = f"{top_count}/{num_raters}"
        new_entry['was_tie_adjudicated'] = adjudicated
        consensus_data.append(new_entry)
        
    print("--- CONSENSUS STRENGTH BREAKDOWN ---")
    print(f"• Unanimous (6/6 agree):      {unanimous} sentences ({unanimous}%)")
    print(f"• Supermajority (5/6 agree):  {supermajority} sentences ({supermajority}%)")
    print(f"• Majority (4/6 agree):       {simple_majority} sentences ({simple_majority}%)")
    print(f"• Split / Tie (<= 3/6):       {split_or_tie} sentences ({split_or_tie}%)")
    print(f"• Author-vs-Consensus Match:  {author_vs_consensus_matches}/100 ({author_vs_consensus_matches}%)\n")
    
    # Save consensus dataset
    with open(CONSENSUS_OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(consensus_data, f, indent=2, ensure_ascii=False)
        
    # Show ties / disputed sentences (Great for Paper Disagreement Analysis!)
    print("--- MOST AMBIGUOUS / DISPUTED SENTENCES (Ties Adjudicated) ---")
    for item, votes, final_lbl in ties_list[:6]:
        print(f"• [{item['id']}] \"{item['text']}\"")
        print(f"  Human Votes: {votes} --> Adjudicated Final: {final_lbl.upper()}")
        
    # Now re-evaluate Llama 3.2 and Gemma 2 against the NEW 6-Human Consensus!
    print("\n" + "=" * 75)
    print("  RE-EVALUATING AI MODELS AGAINST THE 6-HUMAN CONSENSUS GROUND TRUTH")
    print("=" * 75)
    
    y_true_consensus = [d['sentiment'] for d in consensus_data]
    
    for model_name, pred_path in [("Meta LLaMA-3.2-3B", LLAMA_PRED_PATH), ("Google Gemma-2-2B", GEMMA_PRED_PATH)]:
        if not os.path.exists(pred_path):
            continue
        with open(pred_path, 'r', encoding='utf-8') as f:
            preds = json.load(f)
        y_pred = [p['model_prediction'] for p in preds]
        
        acc = sum(1 for yt, yp in zip(y_true_consensus, y_pred) if yt == yp) / len(y_true_consensus)
        mf1 = calculate_macro_f1(y_true_consensus, y_pred)
        
        print(f"\n>> {model_name.upper()}")
        print(f"   Overall Consensus Accuracy: {acc * 100:.2f}% | Macro F1: {mf1:.4f}")
        
        by_dom = defaultdict(list)
        for c_item, yp in zip(consensus_data, y_pred):
            by_dom[c_item['domain']].append((c_item['sentiment'], yp))
            
        print(f"   {'Domain':<20} | {'Acc':<10} | {'Macro F1':<10}")
        print("   " + "-" * 46)
        for dom in ['casual_chat', 'ecommerce', 'customer_support', 'formal_civic']:
            pairs = by_dom[dom]
            d_yt = [p[0] for p in pairs]
            d_yp = [p[1] for p in pairs]
            d_acc = sum(1 for a, b in pairs if a == b) / len(pairs)
            d_mf1 = calculate_macro_f1(d_yt, d_yp)
            print(f"   {dom:<20} | {d_acc*100:>6.2f}%   | {d_mf1:>8.4f}")

if __name__ == '__main__':
    analyze()
