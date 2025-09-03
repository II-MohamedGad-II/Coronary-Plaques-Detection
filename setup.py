"""
Setup and Installation Script for Coronary Plaque Detection System
=================================================================

This script helps set up the environment and verify the installation.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def print_header():
    """Print setup header."""
    print("="*70)
    print("CORONARY PLAQUE DETECTION SYSTEM - SETUP")
    print("="*70)
    print("This script will help you set up the plaque detection environment.")
    print()


def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"✗ Python {version.major}.{version.minor} detected")
        print("  This system requires Python 3.8 or higher")
        print("  Please update your Python installation")
        return False
    else:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True


def check_system_info():
    """Display system information."""
    print("\nSystem Information:")
    print(f"  OS: {platform.system()} {platform.release()}")
    print(f"  Architecture: {platform.machine()}")
    print(f"  Processor: {platform.processor()}")
    
    # Check if GPU is available
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  GPU Available: Yes ({len(gpus)} device(s))")
            for i, gpu in enumerate(gpus):
                print(f"    GPU {i}: {gpu.name}")
        else:
            print("  GPU Available: No (CPU-only mode)")
    except ImportError:
        print("  GPU Check: TensorFlow not installed yet")


def install_requirements():
    """Install required packages."""
    print("\nInstalling required packages...")
    
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("✗ requirements.txt not found")
        print("  Please ensure requirements.txt is in the current directory")
        return False
    
    try:
        # Upgrade pip first
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        
        # Install requirements
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print("✓ All packages installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Installation failed: {e}")
        print("  You may need to install packages manually")
        return False


def verify_models():
    """Check if model files are present."""
    print("\nChecking model files...")
    
    model_files = [
        "Segmentation_model.h5",
        "AutoEncoderModel.h5"
    ]
    
    all_present = True
    for model_file in model_files:
        if os.path.exists(model_file):
            file_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
            print(f"✓ {model_file} - {file_size:.1f} MB")
        else:
            print(f"✗ {model_file} - Not found")
            all_present = False
    
    if not all_present:
        print("\nMissing model files detected.")
        print("Please ensure the following files are in the project directory:")
        for model_file in model_files:
            if not os.path.exists(model_file):
                print(f"  - {model_file}")
    
    return all_present


def test_imports():
    """Test if all required modules can be imported."""
    print("\nTesting module imports...")
    
    required_modules = [
        "tensorflow",
        "cv2",
        "numpy",
        "matplotlib",
        "pandas",
        "sklearn"
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module} - {e}")
            failed_imports.append(module)
    
    return len(failed_imports) == 0


def test_system():
    """Test the detection system with a dummy example."""
    print("\nTesting detection system...")
    
    try:
        # Test basic imports
        from coronary_plaque_detector import CoronaryPlaqueDetector
        from image_preprocessing import ImagePreprocessor
        print("✓ Core modules imported successfully")
        
        # Check if we can create detector instance
        if os.path.exists("Segmentation_model.h5") and os.path.exists("AutoEncoderModel.h5"):
            try:
                detector = CoronaryPlaqueDetector("Segmentation_model.h5", "AutoEncoderModel.h5")
                print("✓ Detection system initialized successfully")
                return True
            except Exception as e:
                print(f"✗ Detection system initialization failed: {e}")
                return False
        else:
            print("⚠ Cannot test detection system - model files missing")
            return False
            
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def create_test_script():
    """Create a simple test script."""
    test_script = '''#!/usr/bin/env python
"""
Simple test script for Coronary Plaque Detection System
"""

import cv2
import numpy as np
from coronary_plaque_detector import CoronaryPlaqueDetector

def test_with_sample_image():
    """Test with a sample image."""
    # Create a dummy coronary image for testing
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    cv2.imwrite("test_image.jpg", dummy_image)
    
    # Initialize detector
    detector = CoronaryPlaqueDetector("Segmentation_model.h5", "AutoEncoderModel.h5")
    
    # Process image
    results = detector.process_image("test_image.jpg", "test_result.jpg")
    
    print("Test completed successfully!")
    print(f"Soft plaques detected: {results['soft_plaque_count']}")
    print(f"Calcified plaques detected: {results['calcified_plaque_count']}")

if __name__ == "__main__":
    test_with_sample_image()
'''
    
    with open("test_system.py", "w") as f:
        f.write(test_script)
    
    print("✓ Test script created: test_system.py")


def print_usage_instructions():
    """Print usage instructions."""
    print("\n" + "="*70)
    print("SETUP COMPLETED - USAGE INSTRUCTIONS")
    print("="*70)
    print("""
The Coronary Plaque Detection System is now ready to use!

BASIC USAGE:
  python cli.py --input your_image.jpg --output result.jpg

ADVANCED OPTIONS:
  # Show processing steps
  python cli.py --input image.jpg --show-steps
  
  # Batch process multiple images
  python cli.py --batch input_folder/ --output-dir results/
  
  # Quality check before processing
  python cli.py --input image.jpg --quality-check
  
  # Save detailed report
  python cli.py --input image.jpg --save-report

DIRECT API USAGE:
  from coronary_plaque_detector import CoronaryPlaqueDetector
  
  detector = CoronaryPlaqueDetector("Segmentation_model.h5", "AutoEncoderModel.h5")
  results = detector.process_image("image.jpg", "result.jpg")

For more help: python cli.py --help
""")


def main():
    """Main setup function."""
    print_header()
    
    # Step 1: Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Step 2: System information
    check_system_info()
    
    # Step 3: Install requirements
    print("\nWould you like to install required packages? (y/n): ", end="")
    if input().lower().startswith('y'):
        if not install_requirements():
            print("Installation failed. Please install packages manually.")
    
    # Step 4: Verify models
    models_ok = verify_models()
    
    # Step 5: Test imports
    imports_ok = test_imports()
    
    # Step 6: Test system (if models are available)
    if models_ok and imports_ok:
        system_ok = test_system()
    else:
        system_ok = False
    
    # Step 7: Create test script
    if imports_ok:
        create_test_script()
    
    # Final summary
    print("\n" + "="*70)
    print("SETUP SUMMARY")
    print("="*70)
    print(f"Python Version: {'✓' if True else '✗'}")
    print(f"Package Installation: {'✓' if imports_ok else '✗'}")
    print(f"Model Files: {'✓' if models_ok else '✗'}")
    print(f"System Test: {'✓' if system_ok else '✗'}")
    
    if models_ok and imports_ok and system_ok:
        print("\n🎉 Setup completed successfully!")
        print_usage_instructions()
    else:
        print("\n⚠ Setup completed with issues.")
        print("Please resolve the issues above before using the system.")
        
        if not models_ok:
            print("\nTo fix model issues:")
            print("1. Ensure Segmentation_model.h5 and AutoEncoderModel.h5 are in the project directory")
            print("2. Download the models from your training environment")
        
        if not imports_ok:
            print("\nTo fix import issues:")
            print("1. Run: pip install -r requirements.txt")
            print("2. Or install packages manually as listed in requirements.txt")


if __name__ == "__main__":
    main()
