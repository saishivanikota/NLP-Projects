from transformers import pipeline

print("Loading summarization model...")

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

print("Model loaded successfully!")
print("Enter the text you want to summarize (or type 'exit' to quit):")

while True:
    text=input(">> ")
    if text.lower() == 'exit':
        print("Exiting the summarization tool. Goodbye!")
        break
    else:
        summary = summarizer(
            text, 
            max_length=150,
            min_length=30, 
            do_sample=False
        )
        print("Summary:")
        print(summary[0]['summary_text'])