# CIFAR-10 Image Classifier

A deep learning image classifier built with PyTorch and MobileNetV2 using transfer learning.

## What it does
Classifies images into 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Approach
- Pretrained MobileNetV2 (trained on ImageNet)
- Froze all layers except final classifier
- Replaced final layer with 10-class output
- Trained on CIFAR-10 (50,000 images) for 5 epochs

## Result
- Peak validation accuracy: 75.3%

## How to run
pip install torch torchvision streamlit matplotlib pillow
python classifier.py   # trains the model
streamlit run app.py   # launches the UI