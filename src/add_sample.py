import json
import os
import sys

DATASET_PATH = os.path.join(os.path.dirname(__file__), '../data/processed/neplish_multi_domain_seed.json')

def load_data():
    if os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_data(data):
    with open(DATASET_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def add_entry(text, domain, sentiment, sub_intent="general", slang=False, english=True, notes=""):
    data = load_data()
    domain_prefix = {
        'casual_chat': 'CHAT',
        'ecommerce': 'ECOM',
        'customer_support': 'CS',
        'formal_civic': 'FORMAL'
    }.get(domain, 'CUSTOM')
    
    existing_domain_count = sum(1 for d in data if d.get('domain') == domain)
    new_id = f"{domain_prefix}_{existing_domain_count + 1:03d}"
    
    new_item = {
        "id": new_id,
        "domain": domain,
        "text": text,
        "sentiment": sentiment,
        "sub_intent": sub_intent,
        "slang_present": slang,
        "has_english_words": english,
        "linguistic_notes": notes
    }
    data.append(new_item)
    save_data(data)
    print(f"✅ Added [{new_id}] under '{domain}' (Sentiment: {sentiment})")
    print(f"Total dataset size: {len(data)} items.\n")

if __name__ == '__main__':
    print("=== Neplish Benchmark Quick Contributor ===")
    if len(sys.argv) >= 4:
        # Command line arguments mode: python3 add_sample.py "text" "domain" "sentiment" "notes"
        t = sys.argv[1]
        d = sys.argv[2]
        s = sys.argv[3]
        n = sys.argv[4] if len(sys.argv) > 4 else ""
        add_entry(t, d, s, notes=n)
    else:
        print("Usage:")
        print("python3 src/add_sample.py \"Kasto babbal hoodie cha!\" \"ecommerce\" \"positive\" \"Praising hoodie quality\"")
