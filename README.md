# 🍬 M&M & Skittles Counter

A Python application that uses computer vision to count M&Ms and Skittles in photos, built with Streamlit and powered by multiple detection algorithms.

Built by Claude Code. This is just me playing around with an idea and seeing how far it could go. I haven't looked at the code.

![Screenshot of the app](./screenshot.png)

## Features

### 🎯 Multiple Detection Methods
- **Simple Circle Detection**: Fast detection using OpenCV's HoughCircles
- **Hybrid Approach**: Enhanced accuracy combining circle detection with contour analysis
- **YOLO Detection**: AI-powered detection using YOLOv8 for highest accuracy
- **Sobel Edge Detection**: Edge-based detection using Sobel operators
- **Sobel Circle Detection**: Combines Sobel edge detection with circle finding
- **Flood Fill Detection**: Region-based detection using flood fill algorithm
- **Marker Distance Detection**: Uses distance transform and watershed algorithm

### 🌈 Color Classification
Automatically identifies and counts candies by color:
- Red, Orange, Yellow, Green, Blue, Purple, Brown

### 🎛️ Adjustable Parameters
- Minimum/Maximum candy size
- Detection sensitivity
- Real-time parameter tuning via web interface

### 📊 Results Display
- Total candy count
- Breakdown by color
- Visual overlay showing detected candies
- Confidence indicators

## Installation

### Prerequisites
- Python 3.8 or higher
- Virtual environment (recommended)

### Setup

1. **Clone and navigate to the project:**
```bash
cd mmm
```

2. **Create and activate virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Usage

1. **Start the application:**
```bash
streamlit run app.py
```

2. **Open your browser** to the displayed URL (typically http://localhost:8501)

3. **Upload an image** of M&Ms or Skittles

4. **Choose detection method** and adjust parameters as needed

5. **View results** with color breakdown and visual detection overlay

## Tips for Best Results

### 📸 Photography Tips
- Use **good, even lighting** (avoid harsh shadows)
- Place candies on a **contrasting background** (white paper works well)
- **Minimize overlapping** candies when possible
- Take photos **from directly above** for best accuracy
- Ensure candies are **clearly visible** and in focus

### 🔧 Parameter Tuning
- **Lower detection sensitivity** if getting false positives
- **Adjust radius settings** based on candy size in your photo
- **Try different detection methods** for challenging images

## Technical Details

### Detection Algorithms

#### Simple Circle Detection
- Uses OpenCV's HoughCircles algorithm
- Fast processing, good for clear, well-separated candies
- Best for: Quick counting with good lighting

#### Hybrid Approach
- Combines HoughCircles with contour analysis
- Includes non-maximum suppression to handle overlaps
- Adaptive thresholding for varying lighting conditions
- Best for: More accurate counting with some overlapping

#### YOLO Detection
- Uses Ultralytics YOLOv8 pre-trained model
- AI-powered object detection
- Fallback to circle detection for candy-specific analysis
- Best for: Highest accuracy, handles complex scenes

#### Sobel Edge Detection
- Uses Sobel operators to detect edges
- Good for candies with clear boundaries
- Best for: Images with strong edge contrast

#### Sobel Circle Detection
- Combines Sobel edge detection with Hough circle transform
- Enhanced edge-based circle finding
- Best for: Well-defined circular candies

#### Flood Fill Detection
- Region growing algorithm
- Identifies connected components
- Best for: Separated candies with uniform colors

#### Marker Distance Detection
- Uses distance transform and watershed segmentation
- Effective for separating touching objects
- Best for: Clustered or touching candies

### Color Classification
- Converts images to HSV color space for robust color detection
- Predefined color ranges optimized for common candy colors
- Analyzes color within detected circular regions

## Project Structure

```
mmm/
├── app.py                        # Main Streamlit application
├── detectors/
│   ├── __init__.py
│   ├── circle_detector.py       # Basic circle detection
│   ├── hybrid_detector.py       # Enhanced hybrid approach
│   ├── yolo_detector.py         # YOLO-based detection
│   ├── sobel_detector.py        # Sobel edge detection
│   ├── sobel_circle_detector.py # Sobel + circle detection
│   ├── flood_fill_detector.py   # Flood fill segmentation
│   └── marker_distance_detector.py # Watershed segmentation
├── test_detectors.py            # Test suite for detectors
├── yolov8n.pt                   # YOLO model file
├── venv/                        # Virtual environment
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Dependencies

- **streamlit**: Web interface framework
- **opencv-python**: Computer vision library
- **ultralytics**: YOLOv8 implementation
- **pillow**: Image processing
- **numpy**: Numerical computations
- **matplotlib**: Plotting and visualization

## Contributing

Feel free to contribute improvements:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Acknowledgments

- OpenCV team for computer vision tools
- Ultralytics for YOLOv8 implementation
- Streamlit team for the excellent web framework
- Research inspiration from various candy detection projects on GitHub