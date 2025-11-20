#!/bin/bash

# ------------------------------
# CONFIG
# ------------------------------
REPO_URL="https://github.com/csarvind2000/MR_BrainClassification.git"
BRANCH="main"

echo "----------------------------------------"
echo "🚀 Uploading to GitHub"
echo "----------------------------------------"

# 1. Create .gitignore if missing
echo "📄 Creating .gitignore..."
cat <<EOL > .gitignore
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
*.pkl
*.pt
*.pth
*.npz

# Virtual env
env/
venv/
.venv/

# Logs
*.log
logs/
tensorboard/

# Cache
.cache/
.temp/

# Medical images
*.nii
*.nii.gz
*.mha
*.mhd
*.nrrd

# Model / Feature files
features.npy
labels.npy
features.csv
labels.csv
classifier.pkl
scaler.pkl

# MedicalNet pretrained weights
MedicalNet/pretrain/*.pth
MedicalNet/pretrain/*.pt

# OS files
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/
EOL

# 2. Initialize git
echo "🔧 Initializing git repository..."
git init

# 3. Add GitHub remote (if not already added)
echo "🔗 Adding remote repository..."
git remote remove origin 2>/dev/null
git remote add origin "$REPO_URL"

# 4. Add files
echo "➕ Adding project files..."
git add .

# 5. Commit
echo "📝 Creating first commit..."
git commit -m "Initial commit: first commit"

# 6. Create & push main branch
echo "🚀 Pushing to GitHub..."
git branch -M $BRANCH
git push -u origin $BRANCH

echo "----------------------------------------"
echo "🎉 Upload Complete!"
echo "Repository: $REPO_URL"
echo "----------------------------------------"
