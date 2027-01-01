# AdaIN Neural Style Transfer

Transform ordinary photographs into artistic images using **Adaptive Instance Normalization (AdaIN)** and Deep Learning. This project uses a pre-trained VGG-19 encoder and a trained decoder network to combine the content of one image with the artistic style of another.

## Why AdaIN Neural Style Transfer?

Traditional Neural Style Transfer methods can be computationally expensive and require optimization for individual image pairs. **AdaIN takes a different approach.** It aligns the feature statistics of content and style images, allowing a trained decoder to generate stylized images efficiently.

Our implementation uses a pre-trained model to perform arbitrary artistic style transfer without retraining the network for every new image.

## Key Capabilities

- **Arbitrary Style Transfer** — Apply artistic styles from different reference images to your photographs.
- **Content Preservation** — Retain the important structures and objects from the original content image.
- **Artistic Style Transformation** — Transfer textures, colours, patterns, and visual characteristics from style images.
- **Adjustable Style Strength** — Control the balance between the original content and the transferred artistic style.
- **Pre-trained Deep Learning Model** — Use a trained decoder and VGG-19 encoder for image transformation.
- **Web-Based Interface** — Upload content and style images and generate stylized outputs through an interactive application.

## How It Works

The project follows the Adaptive Instance Normalization architecture:

1. **Content Encoding** — Extract feature representations from the content image using VGG-19.
2. **Style Encoding** — Extract feature representations from the reference style image.
3. **Adaptive Instance Normalization** — Align the content feature statistics with the style feature statistics.
4. **Image Decoding** — Reconstruct the stylized image using the trained decoder.
5. **Output Generation** — Produce an image combining the content structure and artistic style.

## Built With

- Python
- PyTorch
- VGG-19
- Adaptive Instance Normalization (AdaIN)
- NumPy
- OpenCV
- HTML, CSS and JavaScript
- Flask / Python Web Application

## Model Training

The decoder network is trained using the COCO dataset for content images and a collection of artistic images for style representations.

The training process uses:
- Content reconstruction loss
- Style reconstruction loss
- Adam optimizer
- Pre-trained VGG-19 feature extractor

## Get Started

```bash
# Clone the repository
git clone YOUR_REPOSITORY_URL

# Navigate to the project directory
cd "NST with AdaIN"

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```

Make sure the required pre-trained model weights (`vgg_normalized.pth` and `decoder_final.pth`) are available in their expected directories before running the application.

## Project Goal

To develop an efficient and interactive AI-powered image stylization application that demonstrates how deep learning and Adaptive Instance Normalization can transform everyday photographs into artistic creations.
