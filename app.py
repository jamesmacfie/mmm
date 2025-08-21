import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from detectors.circle_detector import CircleDetector
from detectors.hybrid_detector import HybridDetector
from detectors.yolo_detector import YOLODetector
from detectors.flood_fill_detector import FloodFillDetector
from detectors.sobel_detector import SobelDetector
from detectors.sobel_circle_detector import SobelCircleDetector
from detectors.marker_distance_detector import MarkerDistanceDetector

st.set_page_config(
    page_title="🍬 M&M & Skittles Counter",
    page_icon="🍬",
    layout="wide"
)

def main():
    st.title("🍬 M&M & Skittles Counter")
    st.write("Upload a photo and I'll count the candies for you!")
    
    # Sidebar for detection method selection
    st.sidebar.title("Detection Settings")
    detection_method = st.sidebar.selectbox(
        "Choose Detection Method:",
        ["Simple Circle Detection", "Hybrid Approach", "YOLO Detection", "Flood Fill + Mask", 
         "Sobel Edge Detection", "Sobel + Circle (Liam)", "Distance Transform (Liam)"]
    )
    
    # Advanced parameters
    st.sidebar.subheader("Advanced Parameters")
    
    # Common parameters for most methods
    if detection_method != "YOLO Detection":
        min_radius = st.sidebar.slider("Minimum Radius", 5, 30, 8, help="Minimum size of candies to detect")
        max_radius = st.sidebar.slider("Maximum Radius", 20, 100, 50, help="Maximum size of candies to detect")
        
        # Method-specific parameters
        if detection_method in ["Simple Circle Detection", "Hybrid Approach"]:
            param2 = st.sidebar.slider("Detection Sensitivity", 10, 50, 30, help="Lower values detect more circles")
            enable_ellipse = st.sidebar.checkbox("Enable Ellipse Detection", value=True, 
                                                help="Detect oval-shaped candies (angled Skittles)")
        elif detection_method == "Sobel Edge Detection":
            edge_threshold = st.sidebar.slider("Edge Threshold", 30, 100, 50, help="Threshold for edge detection")
            enable_ellipse = False
        elif detection_method == "Sobel + Circle (Liam)":
            edge_threshold = st.sidebar.slider("Sobel Threshold", 30, 100, 50, help="Threshold for Sobel edge detection")
            circle_sensitivity = st.sidebar.slider("Circle Sensitivity", 10, 40, 20, help="HoughCircles param2 for edge-detected circles")
            enable_ellipse = False
        elif detection_method == "Distance Transform (Liam)":
            saturation_threshold = st.sidebar.slider("Saturation Threshold", 20, 100, 50, help="Minimum saturation for candy detection")
            min_peak_distance = st.sidebar.slider("Peak Distance", 10, 30, 15, help="Minimum distance between candy centers")
            enable_ellipse = False
        else:  # Flood Fill + Mask
            enable_ellipse = False
        
        # Strict mode for noisy backgrounds (available for all methods)
        strict_mode = st.sidebar.checkbox("Strict Mode", value=False,
                                         help="Enable stricter filtering for noisy/textured backgrounds")
        
        # Debug mode
        debug_mode = st.sidebar.checkbox("Debug Mode", value=False,
                                        help="Show detection details")
    else:
        # YOLO Detection
        enable_ellipse = True
        strict_mode = False
        debug_mode = False
    
    # Display method info
    if detection_method == "Simple Circle Detection":
        st.sidebar.info("🔵 Fast detection using circular shape analysis")
    elif detection_method == "Hybrid Approach":
        st.sidebar.info("🟡 Enhanced accuracy combining multiple techniques")
    elif detection_method == "YOLO Detection":
        st.sidebar.info("🟢 AI-powered detection with highest accuracy")
    elif detection_method == "Flood Fill + Mask":
        st.sidebar.info("🟠 Color-based detection using flood fill (coworker suggestion)")
    elif detection_method == "Sobel Edge Detection":
        st.sidebar.info("🟣 Edge-based detection using Sobel filters (coworker suggestion)")
    elif detection_method == "Sobel + Circle (Liam)":
        st.sidebar.info("🟪 Liam's refinement: Sobel edges + HoughCircles")
    elif detection_method == "Distance Transform (Liam)":
        st.sidebar.info("🔶 Liam's method: HSV segmentation + distance transform")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear photo of M&Ms or Skittles"
    )
    
    if uploaded_file is not None:
        # Load and process image
        image = Image.open(uploaded_file)
        
        # Convert PIL to OpenCV format
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Initialize detector based on selection
        if detection_method == "Simple Circle Detection":
            detector = CircleDetector()
            detector.update_parameters(
                min_radius=min_radius, 
                max_radius=max_radius, 
                param2=param2,
                enable_ellipse_detection=enable_ellipse,
                strict_mode=strict_mode
            )
            processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
            
        elif detection_method == "Hybrid Approach":
            detector = HybridDetector()
            detector.update_parameters(
                min_radius=min_radius, 
                max_radius=max_radius, 
                param2=param2,
                enable_ellipse_detection=enable_ellipse,
                strict_mode=strict_mode
            )
            processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
            
        elif detection_method == "Flood Fill + Mask":
            detector = FloodFillDetector()
            detector.update_parameters(
                min_radius=min_radius, 
                max_radius=max_radius,
                strict_mode=strict_mode
            )
            processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
            
        elif detection_method == "Sobel Edge Detection":
            detector = SobelDetector()
            detector.update_parameters(
                min_radius=min_radius, 
                max_radius=max_radius,
                strict_mode=strict_mode
            )
            detector.update_sobel_parameters(edge_threshold_low=edge_threshold)
            processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
            
        elif detection_method == "Sobel + Circle (Liam)":
            detector = SobelCircleDetector()
            detector.update_parameters(
                min_radius=min_radius, 
                max_radius=max_radius,
                strict_mode=strict_mode
            )
            detector.update_sobel_circle_parameters(
                edge_threshold=edge_threshold,
                circle_param2=circle_sensitivity
            )
            processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
            
        elif detection_method == "Distance Transform (Liam)":
            detector = MarkerDistanceDetector()
            detector.update_parameters(
                min_radius=min_radius, 
                max_radius=max_radius,
                strict_mode=strict_mode
            )
            detector.update_marker_parameters(
                saturation_threshold=saturation_threshold,
                min_distance_between_peaks=min_peak_distance
            )
            processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
            
        elif detection_method == "YOLO Detection":
            with st.spinner("Loading YOLO model (this may take a moment on first run)..."):
                detector = YOLODetector()
                processed_img, candy_count, color_counts = detector.detect_and_count(img_array)
        
        # Display images side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption='Uploaded Image', use_container_width=True)
        
        with col2:
            st.subheader("Detection Results")
            processed_img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            st.image(processed_img_rgb, caption='Detected Candies', use_container_width=True)
        
        # Display results below both images
        st.markdown("---")
        
        # Main result
        st.success(f"🎉 Found {candy_count} candies total!")
        
        # Create columns for color breakdown and debug info
        result_col1, result_col2 = st.columns(2)
        
        with result_col1:
            if color_counts:
                st.write("**Breakdown by color:**")
                for color, count in color_counts.items():
                    st.write(f"- {color}: {count}")
        
        with result_col2:
            # Debug information
            if debug_mode and detection_method != "YOLO Detection":
                with st.expander("🔍 Detection Details"):
                    st.write("**Detection Info:**")
                    st.write(f"- Method: {detection_method}")
                    st.write(f"- Strict mode: {'Enabled ✅' if strict_mode else 'Disabled ❌'}")
                    st.write(f"- Min radius: {min_radius}px")
                    st.write(f"- Max radius: {max_radius}px")
                    
                    if detection_method in ["Simple Circle Detection", "Hybrid Approach"]:
                        st.write(f"- Ellipse detection: {'Enabled ✅' if enable_ellipse else 'Disabled ❌'}")
                        st.write(f"- Sensitivity: {param2}")
                        st.write("\n**Color Key:**")
                        st.write("- 🟢 Green outline = Circle detection")
                        st.write("- 🟠 Orange outline = Ellipse detection (angled candy)")
                    elif detection_method == "Flood Fill + Mask":
                        st.write("- Detection: Color-based flood fill")
                        st.write("\n**Color Key:**")
                        st.write("- Colored outlines = Detected by color mask")
                    elif detection_method == "Sobel Edge Detection":
                        st.write(f"- Edge threshold: {edge_threshold}")
                        st.write("- Detection: Edge-based contour analysis")
                        st.write("\n**Color Key:**")
                        st.write("- 🟡 Yellow outline = Sobel edge detection")
                    elif detection_method == "Sobel + Circle (Liam)":
                        st.write(f"- Sobel threshold: {edge_threshold}")
                        st.write(f"- Circle sensitivity: {circle_sensitivity}")
                        st.write("- Detection: Sobel edges + HoughCircles")
                        st.write("\n**Color Key:**")
                        st.write("- 🟪 Magenta outline = Sobel+Circle detection")
                    elif detection_method == "Distance Transform (Liam)":
                        st.write(f"- Saturation threshold: {saturation_threshold}")
                        st.write(f"- Peak distance: {min_peak_distance}")
                        st.write("- Detection: Distance transform + local maxima")
                        st.write("\n**Color Key:**")
                        st.write("- Colored outlines = Distance transform detection")
                    
                    if strict_mode:
                        st.write("\n**Strict Mode Active:**")
                        st.write("- Enhanced filtering for noisy backgrounds")
                        st.write("- Stricter color consistency requirements")
                        st.write("- Higher edge strength thresholds")
    
    else:
        st.info("👆 Please upload an image to get started!")
        
        # Show example images or instructions
        st.subheader("Tips for best results:")
        st.write("""
        - Use good lighting (avoid shadows)
        - Place candies on a contrasting background
        - Avoid overlapping candies when possible
        - Take photos from directly above for best results
        """)

if __name__ == "__main__":
    main()