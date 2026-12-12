"""
run_llama_order_ablation.py
Tests whether LLaMA-3.2-3B's 3-shot neutral collapse is sensitive to exemplar ordering.
Uses the exact same 3 examples, prompt wrapper, and temperature=0.0 as run_fewshot_benchmark.py,
varying only the order of the 3 examples:
  - Order A (original): positive -> negative -> neutral (already saved)
  - Order B: positive -> neutral -> negative
  - Order C: neutral -> negative -> positive
"""

import json
import os
import time
import urllib.request

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "verified_neplish_100.json")
ORDER_A_PATH = os.path.join(BASE_DIR, "data", "processed", "llama3.2_3b_3shot_predictions.json")

EX_POS = ('"Aaja ko momo ta ekdum mitho ra babbal thyo!"', "positive")
EX_NEG = ('"Courier service ekdum dhilo raixa, 1 hapta bho saman naaako."', "negative")
EX_NEU = ('"Bholi bank bihana kati baje khulcha hola?"', "neutral")

ORDERS = {
    "order_b_pos_neu_neg": [EX_POS, EX_NEU, EX_NEG],
    "order_c_neu_neg_pos": [EX_NEU, EX_NEG, EX_POS],
}


def format_examples(ex_list):
    lines = ["Here are 3 examples of how to classify informal Romanized Nepali ('Neplish') sentiment:\n"]
    for i, (sent, lbl) in enumerate(ex_list, 1):
        lines.append(f"Example {i}:\nSentence: {sent}\nSentiment: {lbl}\n")
    return "\n".join(lines)


def query_ollama(prompt, model_name="llama3.2:3b", host="http://localhost:11434"):
    url = f"{host}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    with urllib.request.urlopen(req, timeout=30) as resp:
        latency = time.time() - start
        raw = json.loads(resp.read().decode("utf-8")).get("response", "").strip().lower()
    if "positive" in raw:
        pred = "positive"
    elif "negative" in raw:
        pred = "negative"
    elif "neutral" in raw:
        pred = "neutral"
    else:
        pred = "unknown"
    return pred, latency, raw


def metrics(y_true, y_pred):
    classes = ["positive", "neutral", "negative"]
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) * 100
    f1s = []
    recalls = {}
    pred_counts = {c: sum(1 for p in y_pred if p == c) for c in classes}
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        recalls[c] = rec
    return acc, sum(f1s) / 3.0, recalls, pred_counts


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    y_true = [item["sentiment"] for item in dataset]

    # Load Order A for direct comparison
    with open(ORDER_A_PATH, "r", encoding="utf-8") as f:
        order_a_raw = json.load(f)
    order_a_map = {p["id"]: p["model_prediction"].strip().lower() for p in order_a_raw}
    y_pred_a = [order_a_map[item["id"]] for item in dataset]

    summary = [("Order A (Pos->Neg->Neu) [saved]", *metrics(y_true, y_pred_a))]

    for order_name, ex_list in ORDERS.items():
        print(f"Running llama3.2:3b on {order_name} (100 items)...")
        ex_block = format_examples(ex_list)
        preds = []
        records = []
        for item in dataset:
            prompt = (
                "You are an expert linguistic evaluator for Romanized Nepali ('Neplish').\n"
                "Classify the overall sentiment of the target sentence into ONE label: positive, negative, or neutral.\n"
                "Do not explain. Output strictly the label.\n\n"
                f"{ex_block}\n"
                "Now classify this sentence:\n"
                f"Sentence: \"{item['text']}\"\n"
                "Sentiment:"
            )
            pred, latency, raw = query_ollama(prompt)
            preds.append(pred)
            records.append({
                "id": item["id"],
                "domain": item["domain"],
                "text": item["text"],
                "audited_truth": item["sentiment"],
                "model_prediction": pred,
                "raw_output": raw,
                "latency_seconds": latency,
            })

        out_path = os.path.join(BASE_DIR, "data", "processed", f"llama3.2_3b_3shot_{order_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}")

        label = "Order B (Pos->Neu->Neg)" if "order_b" in order_name else "Order C (Neu->Neg->Pos)"
        summary.append((label, *metrics(y_true, preds)))

    print("\n=== LLaMA-3.2-3B 3-Shot Exemplar Order Ablation (N=100) ===")
    print(f"{'Order':<32} | {'Acc':>6} | {'Macro F1':>8} | {'Pos R':>5} | {'Neu R':>5} | {'Neg R':>5} | {'Pred (P/Nu/Ng)'}")
    print("-" * 92)
    for label, acc, mf1, recs, counts in summary:
        c_str = f"{counts['positive']}/{counts['neutral']}/{counts['negative']}"
        print(f"{label:<32} | {acc:5.1f}% | {mf1:8.4f} | {recs['positive']:5.3f} | {recs['neutral']:5.3f} | {recs['negative']:5.3f} | {c_str}")


if __name__ == "__main__":
    main()
