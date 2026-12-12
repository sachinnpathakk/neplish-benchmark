import json
import os
from collections import Counter

def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def mock_rule_based_baseline(text):
    """
    Simple keyword heuristic baseline to illustrate the evaluation pipeline.
    This serves as 'Baseline 0' before testing modern SLMs (Llama 3.2, Gemma 2).
    """
    text_lower = text.lower()
    positive_keywords = ['babbal', 'ramro', 'helpful', 'favorite', 'super', 'fast']
    negative_keywords = ['cheap', 'waste', 'worst', 'bhaina', 'chaina']
    
    pos_score = sum(1 for kw in positive_keywords if kw in text_lower)
    neg_score = sum(1 for kw in negative_keywords if kw in text_lower)
    
    if pos_score > neg_score:
        return 'positive'
    elif neg_score > pos_score:
        return 'negative'
    else:
        return 'neutral'

def compute_metrics(y_true, y_pred, labels=['positive', 'negative', 'neutral']):
    """
    Computes Precision, Recall, and F1 score per class and Macro F1 using standard Python.
    """
    metrics = {}
    f1_list = []
    
    for label in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != label and yp == label)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp != label)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics[label] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': sum(1 for yt in y_true if yt == label)
        }
        f1_list.append(f1)
        
    macro_f1 = sum(f1_list) / len(f1_list)
    accuracy = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
    
    return metrics, macro_f1, accuracy

def evaluate():
    data_path = os.path.join(os.path.dirname(__file__), '../data/raw/sample_neplish.json')
    data = load_data(data_path)
    print(f"==================================================")
    print(f"  NEPLISH-BENCH: BASELINE EVALUATION PIPELINE")
    print(f"==================================================")
    print(f"Loaded {len(data)} sample Neplish sentences.\n")
    
    y_true = [item['sentiment'] for item in data]
    y_pred = [mock_rule_based_baseline(item['text']) for item in data]
    
    labels = ['positive', 'negative', 'neutral']
    metrics, macro_f1, accuracy = compute_metrics(y_true, y_pred, labels)
    
    print(f"{'Class':<12} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print("-" * 60)
    for label in labels:
        m = metrics[label]
        print(f"{label:<12} | {m['precision']:<10.2f} | {m['recall']:<10.2f} | {m['f1']:<10.2f} | {m['support']:<8}")
    print("-" * 60)
    print(f"Overall Accuracy:  {accuracy * 100:.2f}%")
    print(f"Primary Metric (Macro F1): {macro_f1:.4f}\n")
    
    print("--------------------------------------------------")
    print("  QUALITATIVE ERROR ANALYSIS (Where did it fail?)")
    print("--------------------------------------------------")
    failures = [(item, pred) for item, pred in zip(data, y_pred) if item['sentiment'] != pred]
    if failures:
        for item, pred in failures:
            print(f"• Text: \"{item['text']}\"")
            print(f"  True Label: [{item['sentiment']}]  -->  Predicted: [{pred}]")
            print(f"  Linguistic Note: {item['notes']}\n")
    else:
        print("All predictions matched ground truth on this small test batch.")

if __name__ == '__main__':
    evaluate()
