from transformers import pipeline
print("Loading translation model...")

translator = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-en-fr"
)

print("english to french translation model loaded successfully!")
print("Enter the text you want to translate (or type 'exit' to quit):")
while True:
    text=input(">>enter English text to translate to French: ")
    if text.lower() == 'exit':
        print("Exiting the translation tool. Goodbye!")
        break
    else:
        translation = translator(text)
        print("Translation:")
        print(translation[0]['translation_text'])