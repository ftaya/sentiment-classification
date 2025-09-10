from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load multilingual model
checkpoint = "nlptown/bert-base-multilingual-uncased-sentiment"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

print("🌍 Multilingual Sentiment Analyzer (type 'quit' to exit)\n")

while True:
    text = input("Type a sentence to analyze: ")
    if text.lower() in ["quit", "exit", "q"]:
        print(" Exiting Sentiment Analyzer...")
        break

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(probs, dim=-1).item() + 1  # labels = 1 to 5 stars

    # Show result
    print(f"Sentiment: {predicted_class} ⭐  ({probs[0][predicted_class-1]:.2f} confidence)\n")
