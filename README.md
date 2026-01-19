# Cross-lingual Transfer Learning

A comprehensive demonstration of cross-lingual transfer learning using state-of-the-art multilingual transformer models. This project showcases how models trained on multiple languages can classify text in languages they weren't specifically trained on.

## Features

- **Multiple Model Support**: XLM-RoBERTa, mBERT, mT5, and mDeBERTa
- **Interactive Web Interface**: Streamlit-based UI for easy experimentation
- **Cross-lingual Evaluation**: Comprehensive performance analysis across languages
- **Mock Dataset Generation**: Built-in multilingual test data
- **Visualization Tools**: Interactive charts and performance metrics
- **Model Comparison**: Side-by-side comparison of different models

## Requirements

- Python 3.8+
- CUDA-compatible GPU (optional, for faster inference)
- 8GB+ RAM recommended

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Cross-lingual-Transfer-Learning.git
   cd Cross-lingual-Transfer-Learning
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Command Line Usage

```python
from cross_lingual_transfer_learning import CrossLingualTransferLearning

# Initialize the system
cltl = CrossLingualTransferLearning()

# Load a model
cltl.load_model("XLM-RoBERTa")

# Classify text
result = cltl.classify_text(
    "L'intelligence artificielle révolutionne l'industrie.",
    ["technology", "science", "economy", "politics"]
)

print(f"Prediction: {result['labels'][0]}")
print(f"Confidence: {result['scores'][0]:.3f}")
```

### Web Interface

1. **Launch the Streamlit app**:
   ```bash
   streamlit run cross_lingual_transfer_learning.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Select a model** from the sidebar and click "Load Model"

4. **Enter text** in any supported language and select candidate labels

5. **Click "Classify Text"** to see results

## 🔧 Available Models

| Model | Description | Languages | Best For |
|-------|-------------|-----------|----------|
| **XLM-RoBERTa** | Robust multilingual model | 100+ | General classification |
| **mBERT** | Multilingual BERT | 104 | Balanced performance |
| **mT5** | Multilingual T5 | 101 | Text-to-text tasks |
| **mDeBERTa** | Enhanced DeBERTa | 100+ | High accuracy |

## Supported Languages

The system supports text classification in over 100 languages, including:

- **European**: English, French, Spanish, German, Italian, Portuguese, Russian
- **Asian**: Chinese, Japanese, Korean, Hindi, Arabic
- **Others**: And many more through the multilingual models

## Example Usage

### Basic Classification

```python
# French text classification
text = "L'économie mondiale continue de croître malgré les défis économiques."
labels = ["economy", "sports", "technology", "politics"]

result = cltl.classify_text(text, labels)
# Output: economy with high confidence
```

### Cross-lingual Evaluation

```python
from cross_lingual_transfer_learning import MockMultilingualDataset

# Generate test data
dataset_gen = MockMultilingualDataset()
test_data = dataset_gen.generate_mock_data()

# Evaluate performance
results = cltl.evaluate_cross_lingual_performance(test_data)

# View results
for lang, metrics in results.items():
    print(f"{lang}: {metrics['accuracy']:.3f} accuracy")
```

## Performance Metrics

The system provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy per language
- **Confusion Matrix**: Detailed classification breakdown
- **Confidence Scores**: Model confidence for each prediction
- **Cross-lingual Transfer**: Performance comparison across languages

## Web Interface Features

### Text Classification Tab
- Interactive text input
- Dynamic label selection
- Multi-label classification support
- Real-time confidence visualization

### Model Comparison Tab
- Side-by-side model performance
- Confidence score comparison
- Processing time analysis

### Evaluation Tab
- Cross-lingual performance analysis
- Language-specific metrics
- Interactive confusion matrices
- Performance visualization

### About Tab
- Educational content about cross-lingual transfer learning
- Technical implementation details
- Usage examples and best practices

## Technical Implementation

### Architecture

```
CrossLingualTransferLearning
├── Model Loading & Management
├── Text Classification Pipeline
├── Cross-lingual Evaluation
└── Performance Metrics

MockMultilingualDataset
├── Language Support (10+ languages)
├── Category Definitions
└── Test Data Generation

Streamlit Interface
├── Interactive Classification
├── Model Comparison
├── Evaluation Dashboard
└── Educational Content
```

### Key Components

1. **CrossLingualTransferLearning**: Main class handling model operations
2. **MockMultilingualDataset**: Generates test data for evaluation
3. **Streamlit Interface**: Web-based user interface
4. **Visualization Tools**: Plotly-based interactive charts

## Educational Content

This project serves as both a practical tool and educational resource:

- **Cross-lingual Transfer Learning Concepts**: Understanding how models work across languages
- **Multilingual Model Comparison**: Differences between various architectures
- **Performance Evaluation**: How to measure cross-lingual effectiveness
- **Real-world Applications**: Practical use cases and implementations

## Advanced Usage

### Custom Model Integration

```python
# Add custom models
cltl.models["Custom Model"] = "path/to/custom/model"
cltl.load_model("Custom Model")
```

### Batch Processing

```python
# Process multiple texts
texts = ["Text 1", "Text 2", "Text 3"]
results = []

for text in texts:
    result = cltl.classify_text(text, labels)
    results.append(result)
```

### Fine-tuning Support

The system is designed to support fine-tuning on custom datasets:

```python
# Future enhancement: Fine-tuning capabilities
# cltl.fine_tune_model(training_data, validation_data)
```

## Contributing

Contributions are welcome! Please feel free to submit:

- Bug reports
- Feature requests
- Code improvements
- Documentation enhancements
- Additional language support

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Hugging Face**: For providing the transformers library and model hub
- **Meta AI**: For XLM-RoBERTa and mBERT models
- **Google**: For mT5 model
- **Microsoft**: For mDeBERTa model
- **Streamlit**: For the web interface framework 

## Future Enhancements

- [ ] Fine-tuning capabilities
- [ ] Additional model architectures
- [ ] Real-time translation integration
- [ ] Custom dataset upload
- [ ] API endpoint support
- [ ] Docker containerization
- [ ] Performance optimization
- [ ] Additional evaluation metrics
 
# Cross-lingual-Transfer-Learning
