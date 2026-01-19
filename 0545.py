"""
Project 545: Cross-lingual Transfer Learning - Modern Implementation
==================================================================

This is the original simple implementation that has been modernized and expanded.
For the full-featured version, see cross_lingual_transfer_learning.py

Description:
Cross-lingual transfer learning involves leveraging a model trained in one language 
and applying it to other languages. This enables NLP models to work across languages, 
even with limited data in the target language.

This file contains the original simple implementation for reference.
"""

from transformers import pipeline
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def simple_cross_lingual_demo():
    """
    Simple demonstration of cross-lingual transfer learning using XLM-R.
    This is the original implementation from the project.
    """
    print("Cross-lingual Transfer Learning Demo")
    print("=" * 50)
    
    # 1. Load pre-trained multilingual model for text classification (using XLM-R)
    print("Loading XLM-RoBERTa model...")
    classifier = pipeline("zero-shot-classification", model="xlm-roberta-base")
    print("Model loaded successfully!")
    
    # 2. Provide a French text (target language) for classification
    text_fr = "L'économie mondiale continue de croître malgré les défis économiques."
    
    # 3. Define candidate labels for classification
    candidate_labels = ["economy", "sports", "technology", "politics"]
    
    # 4. Classify the French text using cross-lingual transfer
    print(f"Classifying French text: {text_fr}")
    print(f"Candidate labels: {candidate_labels}")
    
    result_fr = classifier(text_fr, candidate_labels)
    
    # 5. Display the result
    print(f"Results:")
    for i, (label, score) in enumerate(zip(result_fr['labels'], result_fr['scores'])):
        print(f"{i+1}. {label:<12} {score:.3f}")
    
    print(f"Top Prediction: {result_fr['labels'][0]} with confidence {result_fr['scores'][0]:.3f}")
    
    # Additional examples
    print("\n" + "=" * 50)
    print("Additional Cross-lingual Examples:")
    
    examples = [
        ("Spanish", "La inteligencia artificial está revolucionando la industria tecnológica.", 
         ["technology", "science", "economy"]),
        ("German", "Die neue Regierungspolitik zielt darauf ab, die Kohlenstoffemissionen zu reduzieren.", 
         ["politics", "environment", "economy"]),
        ("Italian", "Il nuovo film ha ricevuto elogi critici dai critici cinematografici.", 
         ["entertainment", "art", "culture"])
    ]
    
    for lang, text, labels in examples:
        print(f"{lang}: {text}")
        result = classifier(text, labels)
        print(f"Prediction: {result['labels'][0]} ({result['scores'][0]:.3f})")

if __name__ == "__main__":
    simple_cross_lingual_demo()
