# Defective Product Recognition

An AI-powered demo application for detecting defects in products by comparing original and defective images.

## Features

- **Image Comparison**: Upload original and defective product images for comparison.
- **Defect Detection**: Uses OpenCV to automatically detect and highlight defects through image differencing and contour analysis.
- **AI-Powered Descriptions**: Integrates OpenAI GPT-4o to generate detailed descriptions of identified defects.
- **Web Interface**: Built with Streamlit for easy demo and interaction.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/developerom1/defective-product-recognition.git
   cd defective-product-recognition
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   - Create a `.env` file in the root directory.
   - Add your OpenAI API key: `OPENAI_API_KEY=your_api_key_here`

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

Open your browser to `http://localhost:8502` and upload images to test defect detection.

## How It Works

1. **Image Processing**: Converts images to grayscale and computes the absolute difference.
2. **Defect Identification**: Applies thresholding and morphological operations to isolate defects.
3. **Highlighting**: Uses contour detection to draw bounding boxes around defects.
4. **AI Analysis**: Sends a prompt to OpenAI GPT-4o for generating a human-readable defect description.

## Security

- API keys are stored securely in a `.env` file (not committed to version control).
- Uses environment variables for configuration.

## Demo

This project is designed for demonstration purposes. For production use, consider additional security measures and error handling.

## License

This project is open-source. Please refer to the repository for licensing details.
