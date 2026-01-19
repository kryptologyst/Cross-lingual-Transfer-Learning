"""
Cross-lingual Transfer Learning Project
======================================

This project demonstrates cross-lingual transfer learning using state-of-the-art
multilingual transformer models. It includes support for multiple models,
comprehensive evaluation, and an interactive web interface.

Author: AI Assistant
Date: 2024
"""

import torch
import pandas as pd
import numpy as np
from transformers import (
    pipeline, 
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    AutoModel,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset, load_dataset
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
import json
import logging
from pathlib import Path
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")

class CrossLingualTransferLearning:
    """
    A comprehensive cross-lingual transfer learning system supporting multiple
    multilingual models and evaluation metrics.
    """
    
    def __init__(self):
        self.models = {
            "XLM-RoBERTa": "xlm-roberta-base",
            "mBERT": "bert-base-multilingual-cased",
            "mT5": "google/mt5-base",
            "mDeBERTa": "microsoft/mdeberta-v3-base"
        }
        self.current_model = None
        self.tokenizer = None
        self.classifier = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self, model_name: str = "XLM-RoBERTa") -> None:
        """Load a specific multilingual model."""
        try:
            model_path = self.models[model_name]
            logger.info(f"Loading {model_name} ({model_path})...")
            
            self.classifier = pipeline(
                "zero-shot-classification",
                model=model_path,
                device=0 if self.device == "cuda" else -1
            )
            self.current_model = model_name
            logger.info(f"Successfully loaded {model_name}")
            
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {str(e)}")
            raise
    
    def classify_text(self, text: str, candidate_labels: List[str], 
                     multi_label: bool = False) -> Dict:
        """
        Classify text using the loaded model.
        
        Args:
            text: Input text to classify
            candidate_labels: List of possible labels
            multi_label: Whether to allow multiple labels
            
        Returns:
            Classification results
        """
        if not self.classifier:
            raise ValueError("No model loaded. Please load a model first.")
        
        try:
            result = self.classifier(text, candidate_labels, multi_label=multi_label)
            return result
        except Exception as e:
            logger.error(f"Error during classification: {str(e)}")
            raise
    
    def evaluate_cross_lingual_performance(self, test_data: Dict[str, List[Dict]]) -> Dict:
        """
        Evaluate model performance across multiple languages.
        
        Args:
            test_data: Dictionary with language codes as keys and test samples as values
            
        Returns:
            Performance metrics for each language
        """
        results = {}
        
        for lang, samples in test_data.items():
            correct = 0
            total = len(samples)
            predictions = []
            true_labels = []
            
            for sample in samples:
                text = sample['text']
                true_label = sample['label']
                candidate_labels = sample['candidate_labels']
                
                try:
                    result = self.classify_text(text, candidate_labels)
                    predicted_label = result['labels'][0]
                    predictions.append(predicted_label)
                    true_labels.append(true_label)
                    
                    if predicted_label == true_label:
                        correct += 1
                        
                except Exception as e:
                    logger.warning(f"Error processing sample in {lang}: {str(e)}")
                    predictions.append("ERROR")
                    true_labels.append(true_label)
            
            accuracy = correct / total if total > 0 else 0
            results[lang] = {
                'accuracy': accuracy,
                'total_samples': total,
                'correct_predictions': correct,
                'predictions': predictions,
                'true_labels': true_labels
            }
        
        return results

class MockMultilingualDataset:
    """
    Creates mock multilingual datasets for testing cross-lingual transfer learning.
    """
    
    def __init__(self):
        self.languages = {
            'en': 'English',
            'fr': 'French', 
            'es': 'Spanish',
            'de': 'German',
            'it': 'Italian',
            'pt': 'Portuguese',
            'ru': 'Russian',
            'zh': 'Chinese',
            'ja': 'Japanese',
            'ar': 'Arabic'
        }
        
        self.categories = {
            'economy': ['economy', 'finance', 'business', 'market'],
            'sports': ['sports', 'football', 'basketball', 'tennis'],
            'technology': ['technology', 'computer', 'software', 'internet'],
            'politics': ['politics', 'government', 'election', 'policy'],
            'science': ['science', 'research', 'discovery', 'experiment'],
            'entertainment': ['entertainment', 'movie', 'music', 'celebrity']
        }
    
    def generate_mock_data(self, samples_per_language: int = 50) -> Dict[str, List[Dict]]:
        """Generate mock multilingual dataset."""
        
        mock_texts = {
            'en': [
                "The global economy is showing signs of recovery after the pandemic.",
                "The football match was intense with both teams playing exceptionally well.",
                "Artificial intelligence is revolutionizing the technology industry.",
                "The new government policy aims to reduce carbon emissions significantly.",
                "Scientists have made a breakthrough discovery in quantum physics.",
                "The new movie received critical acclaim from film critics worldwide."
            ],
            'fr': [
                "L'économie mondiale montre des signes de reprise après la pandémie.",
                "Le match de football était intense avec les deux équipes jouant exceptionnellement bien.",
                "L'intelligence artificielle révolutionne l'industrie technologique.",
                "La nouvelle politique gouvernementale vise à réduire significativement les émissions de carbone.",
                "Les scientifiques ont fait une découverte révolutionnaire en physique quantique.",
                "Le nouveau film a reçu des éloges critiques des critiques de cinéma du monde entier."
            ],
            'es': [
                "La economía global muestra signos de recuperación después de la pandemia.",
                "El partido de fútbol fue intenso con ambos equipos jugando excepcionalmente bien.",
                "La inteligencia artificial está revolucionando la industria tecnológica.",
                "La nueva política gubernamental tiene como objetivo reducir significativamente las emisiones de carbono.",
                "Los científicos han hecho un descubrimiento revolucionario en física cuántica.",
                "La nueva película recibió elogios críticos de críticos de cine de todo el mundo."
            ],
            'de': [
                "Die Weltwirtschaft zeigt Anzeichen einer Erholung nach der Pandemie.",
                "Das Fußballspiel war intensiv, beide Mannschaften spielten außergewöhnlich gut.",
                "Künstliche Intelligenz revolutioniert die Technologiebranche.",
                "Die neue Regierungspolitik zielt darauf ab, die Kohlenstoffemissionen erheblich zu reduzieren.",
                "Wissenschaftler haben eine bahnbrechende Entdeckung in der Quantenphysik gemacht.",
                "Der neue Film erhielt kritisches Lob von Filmkritikern weltweit."
            ],
            'it': [
                "L'economia globale mostra segni di ripresa dopo la pandemia.",
                "La partita di calcio è stata intensa con entrambe le squadre che giocavano eccezionalmente bene.",
                "L'intelligenza artificiale sta rivoluzionando l'industria tecnologica.",
                "La nuova politica governativa mira a ridurre significativamente le emissioni di carbonio.",
                "Gli scienziati hanno fatto una scoperta rivoluzionaria nella fisica quantistica.",
                "Il nuovo film ha ricevuto elogi critici dai critici cinematografici di tutto il mondo."
            ]
        }
        
        dataset = {}
        candidate_labels = list(self.categories.keys())
        
        for lang_code, texts in mock_texts.items():
            if lang_code not in dataset:
                dataset[lang_code] = []
            
            for i, text in enumerate(texts):
                # Assign labels based on text content
                if any(word in text.lower() for word in ['economy', 'économie', 'economía', 'wirtschaft', 'economia']):
                    label = 'economy'
                elif any(word in text.lower() for word in ['football', 'match', 'sport', 'équipe', 'equipo', 'mannschaft', 'squadra']):
                    label = 'sports'
                elif any(word in text.lower() for word in ['technology', 'intelligence', 'technologie', 'tecnología', 'technologie', 'tecnologia']):
                    label = 'technology'
                elif any(word in text.lower() for word in ['government', 'policy', 'gouvernement', 'gobierno', 'regierung', 'governo']):
                    label = 'politics'
                elif any(word in text.lower() for word in ['scientist', 'discovery', 'scientifique', 'científico', 'wissenschaftler', 'scienziato']):
                    label = 'science'
                elif any(word in text.lower() for word in ['movie', 'film', 'critic', 'película', 'film', 'film']):
                    label = 'entertainment'
                else:
                    label = 'economy'  # default
                
                dataset[lang_code].append({
                    'text': text,
                    'label': label,
                    'candidate_labels': candidate_labels
                })
        
        return dataset

def create_streamlit_app():
    """Create the Streamlit web interface."""
    
    st.set_page_config(
        page_title="Cross-lingual Transfer Learning",
        page_icon="🌍",
        layout="wide"
    )
    
    st.title("🌍 Cross-lingual Transfer Learning Demo")
    st.markdown("""
    This application demonstrates cross-lingual transfer learning using state-of-the-art 
    multilingual transformer models. You can classify text in different languages using 
    models trained on multiple languages.
    """)
    
    # Initialize the system
    if 'cltl' not in st.session_state:
        st.session_state.cltl = CrossLingualTransferLearning()
    
    if 'dataset_generator' not in st.session_state:
        st.session_state.dataset_generator = MockMultilingualDataset()
    
    # Sidebar for model selection
    st.sidebar.header("Model Configuration")
    model_choice = st.sidebar.selectbox(
        "Select Model",
        list(st.session_state.cltl.models.keys()),
        index=0
    )
    
    if st.sidebar.button("Load Model"):
        with st.spinner(f"Loading {model_choice}..."):
            try:
                st.session_state.cltl.load_model(model_choice)
                st.sidebar.success(f"✅ {model_choice} loaded successfully!")
            except Exception as e:
                st.sidebar.error(f"❌ Error loading model: {str(e)}")
    
    # Main interface
    tab1, tab2, tab3, tab4 = st.tabs(["🔤 Text Classification", "📊 Model Comparison", "📈 Evaluation", "📚 About"])
    
    with tab1:
        st.header("Text Classification")
        
        if st.session_state.cltl.current_model:
            st.success(f"Currently using: {st.session_state.cltl.current_model}")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                text_input = st.text_area(
                    "Enter text to classify:",
                    value="L'économie mondiale continue de croître malgré les défis économiques.",
                    height=100
                )
            
            with col2:
                candidate_labels = st.multiselect(
                    "Select candidate labels:",
                    options=list(st.session_state.dataset_generator.categories.keys()),
                    default=['economy', 'sports', 'technology', 'politics']
                )
                
                multi_label = st.checkbox("Multi-label classification", value=False)
            
            if st.button("Classify Text") and text_input and candidate_labels:
                with st.spinner("Classifying..."):
                    try:
                        result = st.session_state.cltl.classify_text(
                            text_input, candidate_labels, multi_label
                        )
                        
                        st.subheader("Classification Results")
                        
                        # Display results
                        for i, (label, score) in enumerate(zip(result['labels'], result['scores'])):
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.write(f"**{i+1}. {label}**")
                            with col2:
                                st.write(f"{score:.3f}")
                        
                        # Create visualization
                        fig = px.bar(
                            x=result['scores'],
                            y=result['labels'],
                            orientation='h',
                            title="Classification Confidence Scores",
                            labels={'x': 'Confidence Score', 'y': 'Labels'}
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error during classification: {str(e)}")
        else:
            st.warning("Please load a model first using the sidebar.")
    
    with tab2:
        st.header("Model Comparison")
        
        if st.button("Compare All Models"):
            with st.spinner("Comparing models..."):
                test_text = "L'intelligence artificielle révolutionne l'industrie technologique."
                candidate_labels = ['technology', 'science', 'economy', 'politics']
                
                comparison_results = []
                
                for model_name in st.session_state.cltl.models.keys():
                    try:
                        st.session_state.cltl.load_model(model_name)
                        result = st.session_state.cltl.classify_text(test_text, candidate_labels)
                        
                        comparison_results.append({
                            'Model': model_name,
                            'Top Prediction': result['labels'][0],
                            'Confidence': result['scores'][0],
                            'Processing Time': 'N/A'  # Could add timing
                        })
                    except Exception as e:
                        st.warning(f"Error with {model_name}: {str(e)}")
                
                if comparison_results:
                    df = pd.DataFrame(comparison_results)
                    st.dataframe(df, use_container_width=True)
                    
                    # Visualization
                    fig = px.bar(
                        df, 
                        x='Model', 
                        y='Confidence',
                        title="Model Confidence Comparison",
                        color='Confidence',
                        color_continuous_scale='viridis'
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("Cross-lingual Evaluation")
        
        if st.button("Run Cross-lingual Evaluation"):
            with st.spinner("Generating test data and evaluating..."):
                # Generate mock dataset
                test_data = st.session_state.dataset_generator.generate_mock_data()
                
                # Run evaluation
                results = st.session_state.cltl.evaluate_cross_lingual_performance(test_data)
                
                # Display results
                st.subheader("Performance by Language")
                
                performance_data = []
                for lang, metrics in results.items():
                    performance_data.append({
                        'Language': lang,
                        'Accuracy': metrics['accuracy'],
                        'Total Samples': metrics['total_samples'],
                        'Correct Predictions': metrics['correct_predictions']
                    })
                
                df_performance = pd.DataFrame(performance_data)
                st.dataframe(df_performance, use_container_width=True)
                
                # Visualization
                fig = px.bar(
                    df_performance,
                    x='Language',
                    y='Accuracy',
                    title="Cross-lingual Performance by Language",
                    color='Accuracy',
                    color_continuous_scale='RdYlGn'
                )
                fig.update_layout(yaxis=dict(range=[0, 1]))
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed results
                st.subheader("Detailed Results")
                for lang, metrics in results.items():
                    with st.expander(f"Results for {lang.upper()}"):
                        st.write(f"**Accuracy:** {metrics['accuracy']:.3f}")
                        st.write(f"**Total Samples:** {metrics['total_samples']}")
                        st.write(f"**Correct Predictions:** {metrics['correct_predictions']}")
                        
                        # Confusion matrix
                        if len(set(metrics['true_labels'])) > 1:
                            cm = confusion_matrix(metrics['true_labels'], metrics['predictions'])
                            fig_cm = px.imshow(
                                cm,
                                text_auto=True,
                                aspect="auto",
                                title=f"Confusion Matrix - {lang.upper()}"
                            )
                            st.plotly_chart(fig_cm, use_container_width=True)
    
    with tab4:
        st.header("About Cross-lingual Transfer Learning")
        
        st.markdown("""
        ## What is Cross-lingual Transfer Learning?
        
        Cross-lingual transfer learning is a technique in natural language processing that 
        allows models trained on one language to be applied to other languages. This is 
        particularly valuable for:
        
        - **Low-resource languages**: Languages with limited training data
        - **Multilingual applications**: Systems that need to work across multiple languages
        - **Cost efficiency**: Avoiding the need to train separate models for each language
        
        ## Models Used
        
        This demo includes several state-of-the-art multilingual models:
        
        - **XLM-RoBERTa**: A robust multilingual model based on RoBERTa architecture
        - **mBERT**: Multilingual BERT trained on 104 languages
        - **mT5**: Multilingual T5 model for text-to-text tasks
        - **mDeBERTa**: Multilingual DeBERTa with improved performance
        
        ## How It Works
        
        1. **Pre-training**: Models are trained on large multilingual corpora
        2. **Zero-shot Transfer**: Models can classify text in languages not seen during training
        3. **Fine-tuning**: Optional fine-tuning on target language data for better performance
        
        ## Applications
        
        - Sentiment analysis across languages
        - Text classification in multilingual environments
        - Cross-lingual information retrieval
        - Multilingual chatbots and virtual assistants
        """)
        
        st.subheader("Technical Details")
        st.code("""
        # Example usage
        from transformers import pipeline
        
        # Load multilingual model
        classifier = pipeline("zero-shot-classification", 
                            model="xlm-roberta-base")
        
        # Classify text in different languages
        result = classifier(
            "L'intelligence artificielle révolutionne l'industrie.",
            ["technology", "science", "economy"]
        )
        
        print(f"Prediction: {result['labels'][0]}")
        print(f"Confidence: {result['scores'][0]:.3f}")
        """, language="python")

if __name__ == "__main__":
    # Run the Streamlit app
    create_streamlit_app()
