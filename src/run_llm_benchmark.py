import json
import os
import sys
import time
import urllib.request
import urllib.error

def load_dataset(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def check_ollama_status(host="http://localhost:11434"):
    try:
        req = urllib.request.Request(f"{host}/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode('utf-8'))
                models = [m.get('name') for m in data.get('models', [])]
                return True, models
    except Exception:
        return False, []
    return False, []

def query_ollama(prompt, model_name="llama3.2:3b", host="http://localhost:11434"):
    url = f"{host}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }
    data_bytes = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data_bytes, headers={'Content-Type': 'application/json'})
    
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            latency = time.time() - start
            if resp.status == 200:
                result = json.loads(resp.read().decode('utf-8'))
                raw = result.get('response', '').strip().lower()
                
                # Parse output to exact label
                if 'positive' in raw:
                    pred = 'positive'
                elif 'negative' in raw:
                    pred = 'negative'
                elif 'neutral' in raw:
                    pred = 'neutral'
                else:
                    pred = 'unknown'
                return pred, latency, raw
            else:
                return 'error', 0.0, 'http_error'
    except Exception as e:
        return 'connection_error', 0.0, str(e)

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

def run_benchmark(model_name="llama3.2:3b", limit=None):
    dataset_path = os.path.join(os.path.dirname(__file__), '../data/processed/verified_neplish_100.json')
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return

    dataset = load_dataset(dataset_path)
    if limit:
        dataset = dataset[:limit]

    print("=" * 75)
    print(f"  NEPLISH-BENCH: TESTING LOCAL MODEL [{model_name}]")
    print("=" * 75)
    print(f"Dataset Size: {len(dataset)} items\n")

    is_running, installed_models = check_ollama_status()
    if not is_running:
        print("⚠️  Ollama does not appear to be running on http://localhost:11434.")
        print("👉 To start Ollama on your Mac:")
        print("   1. Open the 'Ollama' app from Applications, OR")
        print(f"   2. Run in a terminal: ollama run {model_name}")
        print("\nOnce Ollama is started, re-run this script!")
        return

    print(f"✅ Ollama is running. Available models on your Mac: {installed_models}")
    matching = [m for m in installed_models if model_name in m]
    if not matching:
        print(f"\n⚠️ Model '{model_name}' is not downloaded yet.")
        print(f"👉 Please download it by running in terminal: ollama pull {model_name}")
        return

    print(f"🚀 Running evaluation across {len(dataset)} questions...\n")

    results = []
    y_true = []
    y_pred = []

    for idx, item in enumerate(dataset, 1):
        prompt = f"""You are an expert linguistic evaluator for Romanized Nepali ('Neplish').
Classify the overall sentiment of the following Nepali utterance into exactly ONE label: positive, negative, or neutral.
Do not provide explanations or extra text. Output only the label.

Sentence: "{item['text']}"
Sentiment:"""

        pred, latency, raw = query_ollama(prompt, model_name)
        y_true.append(item['sentiment'])
        y_pred.append(pred)

        status_icon = "✅" if pred == item['sentiment'] else "❌"
        print(f"[{idx:03d}/{len(dataset):03d}] {status_icon} ID: {item['id']} | True: {item['sentiment']:<8} | AI: {pred:<8} ({latency:.2f}s)")

        results.append({
            "id": item['id'],
            "domain": item['domain'],
            "text": item['text'],
            "ground_truth": item['sentiment'],
            "model_prediction": pred,
            "raw_output": raw,
            "latency_seconds": latency,
            "is_correct": (pred == item['sentiment'])
        })

    # Summary Scores
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
    mf1 = calculate_macro_f1(y_true, y_pred)

    print("\n" + "=" * 75)
    print(f"  SCORECARD: {model_name.upper()} ON NEPLISH-BENCH")
    print("=" * 75)
    print(f">> TOTAL ACCURACY:  {acc * 100:.2f}%")
    print(f">> MACRO F1 SCORE: {mf1:.4f}")

    # Domain Breakdown
    from collections import defaultdict
    by_domain = defaultdict(list)
    for r in results:
        by_domain[r['domain']].append(r)

    print("-" * 75)
    print(f"{'Domain':<22} | {'Samples':<8} | {'Accuracy':<12} | {'Correct':<8}")
    print("-" * 75)
    for dom in ['casual_chat', 'ecommerce', 'customer_support', 'formal_civic']:
        items = by_domain[dom]
        d_acc = sum(1 for it in items if it['is_correct']) / len(items) if items else 0.0
        correct_count = sum(1 for it in items if it['is_correct'])
        print(f"{dom:<22} | {len(items):<8} | {d_acc * 100:>6.2f}%     | {correct_count}/{len(items)}")
    print("-" * 75)

    # Save detailed predictions
    output_pred_path = os.path.join(os.path.dirname(__file__), f"../data/processed/{model_name.replace(':', '_')}_predictions.json")
    with open(output_pred_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed predictions saved to: {output_pred_path}")

if __name__ == '__main__':
    model = sys.argv[1] if len(sys.argv) > 1 else "llama3.2:3b"
    limit_val = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run_benchmark(model, limit_val)
