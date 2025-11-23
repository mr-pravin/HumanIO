#!/bin/bash

# ================================
# HumanIO Setup Script
# Author: PRAVIN MR
# Email: mrpravin000@gmail.com
# ================================

echo "==============================="
echo "Setting up HumanIO environment"
echo "==============================="

# 1. Check Python installation
if ! command -v python3 &> /dev/null
then
    echo "Python3 not found! Please install Python 3.10+."
    exit 1
fi

# 2. Check pip installation
if ! command -v pip &> /dev/null
then
    echo "pip not found! Installing pip..."
    python3 -m ensurepip --upgrade
fi

# 3. Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# 4. Activate virtual environment
source venv/bin/activate

# 5. Upgrade pip
pip install --upgrade pip

# 6. Install dependencies
if [ -f "requirements.txt" ]; then
    echo "Installing Python dependencies..."
    pip install -r requirements.txt
else
    echo "requirements.txt not found! Please ensure it exists."
    exit 1
fi

# 7. Permissions for main.py
chmod +x main.py

echo "==============================="
echo "Setup completed!"
echo "Activate your environment: source venv/bin/activate"
echo "Run the project: python main.py"
echo "==============================="
