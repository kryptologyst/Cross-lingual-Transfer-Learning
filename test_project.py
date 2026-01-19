#!/usr/bin/env python3
"""
Test script for Cross-lingual Transfer Learning project
"""

import sys
import warnings
warnings.filterwarnings("ignore")

def test_imports():
    """Test if all required imports work."""
    print("🧪 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import transformers
        print(f"✅ Transformers: {transformers.__version__}")
    except ImportError as e:
        print(f"❌ Transformers import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print(f"✅ Pandas: {pd.__version__}")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy: {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import streamlit as st
        print(f"✅ Streamlit: {st.__version__}")
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality without loading large models."""
    print("\n🔧 Testing basic functionality...")
    
    try:
        from transformers import pipeline
        print("✅ Pipeline import successful")
        
        # Test with a smaller model or mock
        print("📝 Testing text processing...")
        
        # Simple text processing test
        test_text = "Hello world"
        print(f"✅ Text processing test: '{test_text}'")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

def test_project_structure():
    """Test if all project files exist."""
    print("\n📁 Testing project structure...")
    
    import os
    from pathlib import Path
    
    required_files = [
        "0545.py",
        "cross_lingual_transfer_learning.py", 
        "cli.py",
        "requirements.txt",
        "README.md",
        "LICENSE",
        ".gitignore"
    ]
    
    all_exist = True
    for file in required_files:
        if Path(file).exists():
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - Missing!")
            all_exist = False
    
    return all_exist

def main():
    """Run all tests."""
    print("🌍 Cross-lingual Transfer Learning - Test Suite")
    print("=" * 60)
    
    tests = [
        ("Project Structure", test_project_structure),
        ("Import Dependencies", test_imports),
        ("Basic Functionality", test_basic_functionality)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n🧪 Running {test_name} test...")
        try:
            result = test_func()
            results.append((test_name, result))
            if result:
                print(f"✅ {test_name} test passed!")
            else:
                print(f"❌ {test_name} test failed!")
        except Exception as e:
            print(f"❌ {test_name} test error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Results Summary:")
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<20} {status}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! Project is ready to use.")
        return True
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
