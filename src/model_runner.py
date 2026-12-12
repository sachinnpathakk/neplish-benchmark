import json
import requests
import time

class OllamaModelRunner:
    """
    Connects to locally running Ollama on your M2 Mac.
    Models recommended:
      - 'llama3.2:3b'
      - 'gemma2:2b'
      - 'qwen2.5:3b'
    """
    def __init__(self, model_name="llama3.2:3b", host="http://localhost:11434"):
        self.model_name = model_name
        self.url = f"{host}/api/generate"

    def predict_sentiment(self, text):
        prompt = f"""You are an expert NLP classifier for Romanized Nepali ('Neplish').
Classify the sentiment of the following Nepali sentence into exactly ONE word: 'positive', 'negative', or 'neutral'.
Do not provide any explanation, preamble, or punctuation. Answer with only the label.

Sentence: "{text}"
Sentiment:"""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0
            }
        }
        try:
            start_time = time.time()
            resp = requests.post(self.url, json=payload, timeout=30)
            latency = time.time() - start_time
            if resp.status_code == 200:
                raw_answer = resp.json().get('response', '').strip().lower()
                # Clean answer
                if 'positive' in raw_answer:
                    pred = 'positive'
                elif 'negative' in raw_answer:
                    pred = 'negative'
                elif 'neutral' in raw_answer:
                    pred = 'neutral'
                else:
                    pred = 'unknown'
                return pred, latency
            else:
                return 'error', 0.0
        except Exception as e:
            return f"connection_failed", 0.0

if __name__ == '__main__':
    print("Testing OllamaModelRunner initialization...")
    runner = OllamaModelRunner("llama3.2:3b")
    print(f"Runner configured for: {runner.model_name}")
    print("When Ollama is running, call `runner.predict_sentiment(text)` to get predictions.")
