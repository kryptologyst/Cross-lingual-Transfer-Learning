#!/usr/bin/env python3
"""
Command-line interface for Cross-lingual Transfer Learning
"""

import argparse
import sys
from cross_lingual_transfer_learning import CrossLingualTransferLearning, MockMultilingualDataset

def main():
    parser = argparse.ArgumentParser(
        description="Cross-lingual Transfer Learning CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --text "L'économie mondiale continue de croître" --labels economy,sports,technology
  python cli.py --model mBERT --text "La inteligencia artificial revoluciona la industria"
  python cli.py --evaluate --model XLM-RoBERTa
        """
    )
    
    parser.add_argument(
        "--text", 
        type=str, 
        help="Text to classify"
    )
    
    parser.add_argument(
        "--labels", 
        type=str, 
        help="Comma-separated list of candidate labels"
    )
    
    parser.add_argument(
        "--model", 
        type=str, 
        default="XLM-RoBERTa",
        choices=["XLM-RoBERTa", "mBERT", "mT5", "mDeBERTa"],
        help="Model to use for classification"
    )
    
    parser.add_argument(
        "--evaluate", 
        action="store_true",
        help="Run cross-lingual evaluation"
    )
    
    parser.add_argument(
        "--compare", 
        action="store_true",
        help="Compare all available models"
    )
    
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Initialize the system
    cltl = CrossLingualTransferLearning()
    
    try:
        if args.evaluate:
            print(f"🔍 Running cross-lingual evaluation with {args.model}...")
            cltl.load_model(args.model)
            
            dataset_gen = MockMultilingualDataset()
            test_data = dataset_gen.generate_mock_data()
            
            results = cltl.evaluate_cross_lingual_performance(test_data)
            
            print("\n📊 Cross-lingual Performance Results:")
            print("=" * 50)
            for lang, metrics in results.items():
                print(f"{lang.upper():>3}: {metrics['accuracy']:.3f} accuracy "
                      f"({metrics['correct_predictions']}/{metrics['total_samples']})")
            
            avg_accuracy = sum(m['accuracy'] for m in results.values()) / len(results)
            print(f"\n📈 Average Accuracy: {avg_accuracy:.3f}")
            
        elif args.compare:
            print("🔄 Comparing all available models...")
            test_text = "L'intelligence artificielle révolutionne l'industrie technologique."
            candidate_labels = ['technology', 'science', 'economy', 'politics']
            
            print(f"\nTest Text: {test_text}")
            print(f"Candidate Labels: {', '.join(candidate_labels)}")
            print("\n" + "=" * 60)
            
            for model_name in cltl.models.keys():
                try:
                    cltl.load_model(model_name)
                    result = cltl.classify_text(test_text, candidate_labels)
                    
                    print(f"\n🤖 {model_name}:")
                    print(f"   Top Prediction: {result['labels'][0]}")
                    print(f"   Confidence: {result['scores'][0]:.3f}")
                    
                    if args.verbose:
                        print("   All Scores:")
                        for label, score in zip(result['labels'], result['scores']):
                            print(f"     {label}: {score:.3f}")
                            
                except Exception as e:
                    print(f"\n❌ {model_name}: Error - {str(e)}")
        
        elif args.text and args.labels:
            print(f"🔤 Classifying text with {args.model}...")
            cltl.load_model(args.model)
            
            labels = [label.strip() for label in args.labels.split(',')]
            result = cltl.classify_text(args.text, labels)
            
            print(f"\n📝 Text: {args.text}")
            print(f"🏷️  Labels: {', '.join(labels)}")
            print(f"🤖 Model: {args.model}")
            print("\n" + "=" * 50)
            
            print("📊 Classification Results:")
            for i, (label, score) in enumerate(zip(result['labels'], result['scores'])):
                print(f"{i+1}. {label:<15} {score:.3f}")
            
            print(f"\n✅ Top Prediction: {result['labels'][0]} ({result['scores'][0]:.3f})")
            
        else:
            parser.print_help()
            print("\n💡 Quick Examples:")
            print("  python cli.py --text 'Hello world' --labels 'greeting,farewell'")
            print("  python cli.py --evaluate --model mBERT")
            print("  python cli.py --compare")
            
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
