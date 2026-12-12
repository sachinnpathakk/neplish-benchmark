import json
import os
import sys
import time
import urllib.request
from collections import defaultdict

FINAL_DATA_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/neplish_bench_v1_final.json')

# 3 brand-new Neplish examples (NOT in the 100-item test set to prevent data leakage!)
FEW_SHOT_EXAMPLES = """Here are 3 examples of how to classify informal Romanized Nepali ('Neplish') sentiment:

Example 1:
Sentence: "Aaja ko momo ta ekdum mitho ra babbal thyo!"
Sentiment: positive

Example 2:
Sentence: "Courier service ekdum dhilo raixa, 1 hapta bho saman naaako."
Sentiment: negative

Example 3:
Sentence: "Bholi bank bihana kati baje khulcha hola?"
Sentiment: neutral
"""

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
        "options": {"temperature": 0.0}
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
                if 'positive' in raw:
                    pred = 'positive'
                elif 'negative' in raw:
                    pred = 'negative'
                elif 'neutral' in raw:
                    pred = 'neutral'
                else:
                    pred = 'unknown'
                return pred, latency, raw
            return 'error', 0.0, 'http_error'
    except Exception as e:
        return 'connection_error', 0.0, str(e)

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

def run_benchmark(model_name="llama3.2:3b", mode="3-shot"):
    dataset = load_dataset(FINAL_DATA_PATH)
    
    print("=" * 75)
    print(f"  NEPLISH-BENCH: RUNNING [{model_name.upper()}] IN [{mode.upper()}] MODE")
    print("=" * 75)
    
    is_running, installed_models = check_ollama_status()
    if not is_running:
        print("⚠️ Ollama is not running. Start the Ollama app or run `ollama serve` in Terminal.")
        return
        
    if not any(model_name in m for m in installed_models):
        print(f"⚠️ Model '{model_name}' is not downloaded yet.")
        print(f"👉 Run this command first: ollama pull {model_name}")
        return

    results = []
    y_true_audited = []
    y_true_engaged = []
    y_pred = []

    for idx, item in enumerate(dataset, 1):
        if mode == "3-shot":
            prompt = f"""You are an expert linguistic evaluator for Romanized Nepali ('Neplish').
Classify the overall sentiment of the target sentence into ONE label: positive, negative, or neutral.
Do not explain. Output strictly the label.

{FEW_SHOT_EXAMPLES}
Now classify this sentence:
Sentence: "{item['text']}"
Sentiment:"""
        else:
            prompt = f"""You are an expert linguistic evaluator for Romanized Nepali ('Neplish').
Classify the overall sentiment of the following Nepali utterance into exactly ONE label: positive, negative, or neutral.
Do not provide explanations or extra text. Output only the label.

Sentence: "{item['text']}"
Sentiment:"""

        pred, latency, raw = query_ollama(prompt, model_name)
        audited_lbl = item['sentiment']
        engaged_lbl = item['final_consensus_sentiment']
        
        y_true_audited.append(audited_lbl)
        y_true_engaged.append(engaged_lbl)
        y_pred.append(pred)

        icon = "✅" if pred == audited_lbl else "❌"
        print(f"[{idx:03d}/100] {icon} {item['id']} | Audited: {audited_lbl:<8} | AI: {pred:<8} ({latency:.2f}s)")

        results.append({
            "id": item['id'],
            "domain": item['domain'],
            "text": item['text'],
            "audited_truth": audited_lbl,
            "engaged_consensus": engaged_lbl,
            "model_prediction": pred,
            "latency_seconds": latency
        })

    # Print Comparison Metrics
    acc_aud = sum(1 for a, b in zip(y_true_audited, y_pred) if a == b) / 100
    mf1_aud = calculate_macro_f1(y_true_audited, y_pred)
    acc_eng = sum(1 for a, b in zip(y_true_engaged, y_pred) if a == b) / 100
    mf1_eng = calculate_macro_f1(y_true_engaged, y_pred)

    print("\n" + "=" * 75)
    print(f"  FINAL RESULTS: {model_name.upper()} ({mode.upper()})")
    print("=" * 75)
    print(f">> Against Audited Truth:   Accuracy = {acc_aud*100:.2f}% | Macro F1 = {mf1_aud:.4f}")
    print(f">> Against Engaged (κ=0.65): Accuracy = {acc_eng*100:.2f}% | Macro F1 = {mf1_eng:.4f}")
    print("-" * 75)
    print(f"{'Domain':<20} | {'Audited Acc':<15} | {'Engaged Acc':<15}")
    print("-" * 75)
    by_dom = defaultdict(list)
    for r in results:
        by_dom[r['domain']].append(r)
    for dom in ['casual_chat', 'ecommerce', 'customer_support', 'formal_civic']:
        items = by_dom[dom]
        d_aud = sum(1 for it in items if it['model_prediction'] == it['audited_truth']) / len(items)
        d_eng = sum(1 for it in items if it['model_prediction'] == it['engaged_consensus']) / len(items)
        print(f"{dom:<20} | {d_aud*100:>6.2f}%        | {d_eng*100:>6.2f}%")
    print("-" * 75)

    safe_model = model_name.replace(':', '_')
    safe_mode = mode.replace('-', '')
    out_path = os.path.join(os.path.dirname(__file__), f"../data/processed/{safe_model}_{safe_mode}_predictions.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved predictions to: {out_path}")

if __name__ == '__main__':
    m = sys.argv[1] if len(sys.argv) > 1 else "llama3.2:3b"
    md = sys.argv[2] if len(sys.argv) > 2 else "3-shot"
    run_benchmark(m, md)
