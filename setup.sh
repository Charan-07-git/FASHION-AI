#!/bin/bash
# Fashion AI Project - Linux Setup Script

echo "============================================"
echo "  Fashion AI Project - Setup"
echo "============================================"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found. Install with: sudo apt install python3 python3-venv"
    exit 1
fi

# Create virtual environment
echo ""
echo "[1/4] Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "  Created venv/"
else
    echo "  venv/ already exists"
fi

# Activate and upgrade pip
echo ""
echo "[2/4] Upgrading pip..."
source venv/bin/activate
pip install --upgrade pip

# Install requirements
echo ""
echo "[3/4] Installing dependencies..."
pip install -r requirements.txt

# Create dataset directories
echo ""
echo "[4/4] Creating dataset directories..."
mkdir -p datasets/DeepFashion2/img_highres
mkdir -p datasets/DeepFashion2/annotations
mkdir -p datasets/FashionIQ/images
mkdir -p datasets/FashionIQ/captions
mkdir -p datasets/Polyvore/images
mkdir -p datasets/Polyvore/metadata
echo "  Dataset directories created"

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "To activate the environment:"
echo "  source venv/bin/activate"
echo ""
echo "Next steps:"
echo "  1. Download datasets (see datasets/DOWNLOAD_GUIDE.md)"
echo "  2. Run preprocessing: python scripts/preprocess_deepfashion2.py"
