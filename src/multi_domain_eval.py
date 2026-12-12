import json
import os
import sys
from collections import defaultdict

def load_dataset(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def baseline_classifier(text):
    """
    Keyword & heuristic classifier serving as Baseline 0.
    In later stages, this is replaced by Ollama / MLX model calls.
    """
    text_lower = text.lower()
    
    positive_words = [
        'babbal', 'ramro', 'premium', 'congratulations', 'khusi', 'perfectly', 
        'safe', 'best', 'politely', 'solve', 'sakiyo', 'genuine', 'clean', 
        'soft', 'thanks', 'instant', 'smooth', 'impressive', 'great', 'fast'
    ]
    negative_words = [
        'jhur', 'cheap', 'duplicate', 'cancel', 'slow', 'frustrating', 'broken', 
        'cut', 'katisakyo', "don't buy", 'drain', 'overpriced', 'irresponsible', 
        'error', 'scratch', 'hawa', 'dimag kharab', 'khera gayo', 'overrated',
        'tatotato', 'bore', 'leak', 'fail', 'stuck', 'delay', 'ghus', 'unresponsive'
    ]
    
    pos_score = sum(1 for w in positive_words if w in text_lower)
    neg_score = sum(1 for w in negative_words if w in text_lower)
    
    if pos_score > neg_score:
        return 'positive'
    elif neg_score > pos_score:
        return 'negative'
    else:
        return 'neutral'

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
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

def run_evaluation(data_filename='verified_neplish_100.json'):
    dataset_path = os.path.join(os.path.dirname(__file__), '../data/processed', data_filename)
    if not os.path.exists(dataset_path):
        dataset_path = os.path.join(os.path.dirname(__file__), '../data/processed/neplish_multi_domain_seed.json')
        
    data = load_dataset(dataset_path)
    
    print("=" * 75)
    print(f"  NEPLISH-BENCH: BENCHMARK RESULTS ON '{os.path.basename(dataset_path)}'")
    print("=" * 75)
    print(f"Total Verified Utterances: {len(data)}\n")
    
    # 1. Overall Performance
    y_true_all = [item['sentiment'] for item in data]
    y_pred_all = [baseline_classifier(item['text']) for item in data]
    
    overall_acc = sum(1 for yt, yp in zip(y_true_all, y_pred_all) if yt == yp) / len(y_true_all)
    overall_macro_f1 = calculate_macro_f1(y_true_all, y_pred_all)
    
    print(f">> OVERALL ACCURACY:  {overall_acc * 100:.2f}%")
    print(f">> OVERALL MACRO F1: {overall_macro_f1:.4f}\n")
    
    # 2. Domain-by-Domain Breakdown
    by_domain = defaultdict(list)
    for item in data:
        by_domain[item['domain']].append(item)
        
    print("-" * 75)
    print(f"{'Domain':<22} | {'Samples':<8} | {'Accuracy':<12} | {'Macro F1':<10}")
    print("-" * 75)
    
    for domain in ['casual_chat', 'ecommerce', 'customer_support', 'formal_civic']:
        items = by_domain[domain]
        y_true = [it['sentiment'] for it in items]
        y_pred = [baseline_classifier(it['text']) for it in items]
        acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
        mf1 = calculate_macro_f1(y_true, y_pred)
        print(f"{domain:<22} | {len(items):<8} | {acc * 100:>6.2f}%     | {mf1:>8.4f}")
        
    print("-" * 75)
    
    # 3. Sample Errors
    failures = [(item, baseline_classifier(item['text'])) for item in data if item['sentiment'] != baseline_classifier(item['text'])]
    print(f"\nTotal Errors: {len(failures)} / {len(data)} (Fail Rate: {len(failures)/len(data)*100:.1f}%)")
    print("\n----------------------------------------------------------------------")
    print("  SAMPLE ACADEMIC ERROR CASES (First 4 Failure Cases)")
    print("----------------------------------------------------------------------")
    for idx, (item, pred) in enumerate(failures[:4], 1):
        print(f"[{idx}] ID: {item['id']} ({item['domain']})")
        print(f"    Text: \"{item['text']}\"")
        print(f"    Ground Truth: {item['sentiment'].upper()} --> Predicted: {pred.upper()}")
        print(f"    Context: {item['context']}")
        print(f"    Linguistic Reason: {item['linguistic_notes']}\n")

if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else 'verified_neplish_100.json'
    run_evaluation(target)
