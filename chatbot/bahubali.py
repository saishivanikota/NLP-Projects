from transformers import pipeline

print("Loading Bahubali model...")

qa = pipeline(
    "question-answering",  
    model="distilbert-base-uncased-distilled-squad"
)
print("Bahubali model loaded successfully!")

try:
    with open("bahubali.txt", "r") as file:
        context = file.read()
except FileNotFoundError:
    print("Bahubali Story not found.")
    exit()

print("Enter your question about Bahubali (or type 'exit' to quit):")
while True:
    question = input(">> ")
    if question.lower() == 'exit':
        print("Exiting the Bahubali QA tool. Goodbye!")
        break
    else:
        answer = qa(question=question, context=context)
        print("Answer:")
        print(answer['answer'])