import spacy
import nltk
import os

def setup():
    print("--- Starting NLP Resource Download ---")
    
    # Download spaCy model
    print("Downloading spaCy 'en_core_web_sm'...")
    try:
        spacy.cli.download("en_core_web_sm")
    except Exception as e:
        print(f"Error downloading spaCy model: {e}")

    # Download NLTK data
    resources = ['punkt', 'punkt_tab', 'stopwords']
    for resource in resources:
        print(f"Downloading NLTK resource: {resource}...")
        try:
            nltk.download(resource)
        except Exception as e:
            print(f"Error downloading NLTK resource {resource}: {e}")
            
    print("--- NLP Resource Download Complete ---")

if __name__ == "__main__":
    setup()
