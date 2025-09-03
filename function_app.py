"""
Azure Function App for Coronary Plaque Detection API
===================================================

This Azure Function provides an HTTP API endpoint for coronary plaque detection.
It accepts an image file and returns the processed image with detected plaques.

API Endpoint: POST /api/detect_plaques
"""

import azure.functions as func
import logging
import base64
import json
import io
import os
import tempfile
import traceback
from PIL import Image
import cv2
import numpy as np

# Import our detection system
try:
    from coronary_plaque_detector import CoronaryPlaqueDetector
    from image_preprocessing import QualityAssessment
except ImportError as e:
    logging.error(f"Failed to import detection modules: {e}")

app = func.FunctionApp()

def get_cors_headers():
    """Get CORS headers for all responses"""
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Requested-With",
        "Access-Control-Max-Age": "86400"
    }

# Global detector instance (initialized once)
detector = None

# OPTIONS handler for CORS preflight requests
@app.route(route="detect_plaques", methods=["OPTIONS"])
def detect_plaques_options(req: func.HttpRequest) -> func.HttpResponse:
    """Handle CORS preflight requests for detect_plaques endpoint."""
    return func.HttpResponse("", status_code=200, headers=get_cors_headers())

@app.route(route="analyze_image", methods=["OPTIONS"])
def analyze_image_options(req: func.HttpRequest) -> func.HttpResponse:
    """Handle CORS preflight requests for analyze_image endpoint."""
    return func.HttpResponse("", status_code=200, headers=get_cors_headers())

@app.route(route="detect_image", methods=["OPTIONS"])
def detect_image_options(req: func.HttpRequest) -> func.HttpResponse:
    """Handle CORS preflight requests for detect_image endpoint."""
    return func.HttpResponse("", status_code=200, headers=get_cors_headers())

@app.route(route="detect_png", methods=["OPTIONS"])
def detect_png_options(req: func.HttpRequest) -> func.HttpResponse:
    """Handle CORS preflight requests for detect_png endpoint."""
    return func.HttpResponse("", status_code=200, headers=get_cors_headers())

def initialize_detector():
    """Initialize the plaque detector (called once)."""
    global detector
    
    if detector is None:
        try:
            logging.info("Initializing plaque detection system...")
            
            # Get the directory where this function is running
            current_dir = os.path.dirname(os.path.abspath(__file__))
            
            # Model paths - models are in the same directory as the function
            seg_model_path = os.path.join(current_dir, "Segmentation_model.h5")
            ae_model_path = os.path.join(current_dir, "AutoEncoderModel.h5")
            
            # Check if models exist
            if not os.path.exists(seg_model_path):
                raise FileNotFoundError(f"Segmentation model not found: {seg_model_path}")
            if not os.path.exists(ae_model_path):
                raise FileNotFoundError(f"AutoEncoder model not found: {ae_model_path}")
            
            # Initialize detector
            detector = CoronaryPlaqueDetector(seg_model_path, ae_model_path)
            logging.info("✓ Plaque detection system initialized successfully")
            
        except Exception as e:
            logging.error(f"Failed to initialize detector: {e}")
            logging.error(traceback.format_exc())
            raise

@app.route(route="detect_plaques", methods=["POST"])
def detect_plaques(req: func.HttpRequest) -> func.HttpResponse:
    """
    HTTP endpoint for plaque detection.
    
    Expected input:
    - POST request with multipart/form-data containing an image file
    - OR JSON with base64 encoded image
    
    Query Parameters:
    - format=json (default): Returns JSON with base64 encoded processed image
    - format=image: Returns processed image file directly (JPG)
    
    Returns:
    - JSON response with detection results OR direct image file
    """
    logging.info('Processing plaque detection request...')
    
    try:
        # Initialize detector if not already done
        if detector is None:
            initialize_detector()
        
        # Check return format preference
        return_format = req.params.get('format', 'json').lower()
        
        # Parse input
        image_data = None
        input_format = None
        filename = "processed_image.jpg"
        
        # Try to get image from form data first
        try:
            files = req.files
            if files and len(files) > 0:
                image_file = files[list(files.keys())[0]]
                image_data = image_file.read()
                input_format = "multipart"
                filename = getattr(image_file, 'filename', 'uploaded_image.jpg')
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filename += '.jpg'
                logging.info("Received image via multipart/form-data")
        except Exception as e:
            logging.warning(f"Failed to parse multipart data: {e}")
        
        # Try to get image from JSON if multipart failed
        if image_data is None:
            try:
                json_data = req.get_json()
                if json_data and 'image' in json_data:
                    # Decode base64 image
                    image_base64 = json_data['image']
                    # Remove data URL prefix if present
                    if ',' in image_base64:
                        image_base64 = image_base64.split(',')[1]
                    image_data = base64.b64decode(image_base64)
                    input_format = "json"
                    logging.info("Received image via JSON base64")
            except Exception as e:
                logging.warning(f"Failed to parse JSON data: {e}")
        
        if image_data is None:
            cors_headers = get_cors_headers()
            cors_headers["Content-Type"] = "application/json"
            return func.HttpResponse(
                json.dumps({
                    "error": "No image data found",
                    "message": "Please provide an image file via multipart/form-data or base64 in JSON"
                }),
                status_code=400,
                headers=cors_headers
            )
        
        # Save image to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_input:
            temp_input.write(image_data)
            temp_input_path = temp_input.name
        
        # Create temporary output file path
        temp_output_path = temp_input_path.replace('.jpg', '_result.jpg')
        
        try:
            logging.info("Starting plaque detection processing...")
            
            # Perform quality assessment
            image = cv2.imread(temp_input_path)
            quality_result = QualityAssessment.assess_image_quality(image)
            
            # Process image
            results = detector.process_image(
                temp_input_path,
                temp_output_path,
                show_steps=False
            )
            
            # Read the processed image
            with open(temp_output_path, 'rb') as f:
                output_image_data = f.read()
            
            # Calculate totals and risk
            total_plaques = results['soft_plaque_count'] + results['calcified_plaque_count']
            if total_plaques > 20:
                risk_level = "High"
            elif total_plaques > 10:
                risk_level = "Medium"
            elif total_plaques > 0:
                risk_level = "Low"
            else:
                risk_level = "Minimal"
            
            logging.info(f"✓ Processing completed: {total_plaques} plaques detected")
            
            # Return based on requested format
            if return_format == 'image':
                # Return processed image as JPG file
                processed_filename = filename.replace('.', '_processed.')
                cors_headers = get_cors_headers()
                cors_headers.update({
                    "Content-Type": "image/jpeg",
                    "Content-Disposition": f"attachment; filename=\"{processed_filename}\"",
                    "X-Soft-Plaques": str(results['soft_plaque_count']),
                    "X-Calcified-Plaques": str(results['calcified_plaque_count']),
                    "X-Total-Plaques": str(total_plaques),
                    "X-Risk-Assessment": risk_level,
                    "X-Quality-Score": str(quality_result['quality_score']),
                    "X-Quality-Rating": quality_result['overall_quality'],
                    "X-Detector-Version": "1.0",
                    "X-Algorithm-Accuracy": ">90%",
                    "Access-Control-Expose-Headers": "X-Soft-Plaques,X-Calcified-Plaques,X-Total-Plaques,X-Risk-Assessment,X-Quality-Score,X-Quality-Rating"
                })
                return func.HttpResponse(
                    output_image_data,
                    status_code=200,
                    headers=cors_headers
                )
            else:
                # Return JSON with base64 encoded image (default behavior)
                output_image_base64 = base64.b64encode(output_image_data).decode('utf-8')
                
                response_data = {
                    "status": "success",
                    "processing_info": {
                        "soft_plaques_detected": results['soft_plaque_count'],
                        "calcified_plaques_detected": results['calcified_plaque_count'],
                        "total_plaques_detected": total_plaques,
                        "risk_assessment": risk_level,
                        "image_quality": {
                            "overall_quality": quality_result['overall_quality'],
                            "quality_score": quality_result['quality_score'],
                            "recommendations": quality_result['recommendations']
                        }
                    },
                    "result_image": f"data:image/jpeg;base64,{output_image_base64}",
                    "metadata": {
                        "detector_version": "1.0",
                        "algorithm_accuracy": ">90%",
                        "input_format": input_format,
                        "timestamp": results.get('timestamp', 'unknown')
                    }
                }
                
                cors_headers = get_cors_headers()
                cors_headers["Content-Type"] = "application/json"
                return func.HttpResponse(
                    json.dumps(response_data),
                    status_code=200,
                    headers=cors_headers
                )
            
        finally:
            # Clean up temporary files
            try:
                os.unlink(temp_input_path)
                if os.path.exists(temp_output_path):
                    os.unlink(temp_output_path)
            except Exception as e:
                logging.warning(f"Failed to clean up temp files: {e}")
    
    except Exception as e:
        logging.error(f"Error in plaque detection: {e}")
        logging.error(traceback.format_exc())
        
        cors_headers = get_cors_headers()
        cors_headers["Content-Type"] = "application/json"
        return func.HttpResponse(
            json.dumps({
                "status": "error",
                "error": str(e),
                "message": "Internal server error during plaque detection"
            }),
            status_code=500,
            headers=cors_headers
        )

@app.route(route="detect_png", methods=["POST"])
def detect_png(req: func.HttpRequest) -> func.HttpResponse:
    """
    HTTP endpoint for plaque detection that returns PNG image.
    
    Expected input:
    - POST request with multipart/form-data containing an image file
    
    Returns:
    - Processed image as PNG file with detection results in headers
    """
    logging.info('Processing PNG detection request...')
    
    try:
        # Initialize detector if not already done
        if detector is None:
            initialize_detector()
        
        # Get image from form data
        image_data = None
        filename = "processed_image.png"
        
        try:
            files = req.files
            if files and len(files) > 0:
                image_file = files[list(files.keys())[0]]
                image_data = image_file.read()
                filename = getattr(image_file, 'filename', 'uploaded_image.jpg')
                # Change extension to PNG
                if '.' in filename:
                    filename = filename.rsplit('.', 1)[0] + '_processed.png'
                else:
                    filename += '_processed.png'
                logging.info(f"Received image file: {filename}")
        except Exception as e:
            logging.warning(f"Failed to parse multipart data: {e}")
        
        if image_data is None:
            return func.HttpResponse(
                json.dumps({
                    "error": "No image file found",
                    "message": "Please provide an image file via multipart/form-data"
                }),
                status_code=400,
                headers={"Content-Type": "application/json"}
            )
        
        # Save image to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_input:
            temp_input.write(image_data)
            temp_input_path = temp_input.name
        
        # Create temporary output file path for PNG
        temp_output_path = temp_input_path.replace('.jpg', '_result.png')
        
        try:
            logging.info("Starting plaque detection processing...")
            
            # Perform quality assessment
            image = cv2.imread(temp_input_path)
            quality_result = QualityAssessment.assess_image_quality(image)
            
            # Process image
            results = detector.process_image(
                temp_input_path,
                temp_input_path.replace('.jpg', '_temp_result.jpg'),
                show_steps=False
            )
            
            # Read the processed JPG and convert to PNG for better quality
            processed_jpg = cv2.imread(temp_input_path.replace('.jpg', '_temp_result.jpg'))
            cv2.imwrite(temp_output_path, processed_jpg)
            
            # Read the PNG image
            with open(temp_output_path, 'rb') as f:
                output_image_data = f.read()
            
            # Calculate totals and risk
            total_plaques = results['soft_plaque_count'] + results['calcified_plaque_count']
            if total_plaques > 20:
                risk_level = "High"
            elif total_plaques > 10:
                risk_level = "Medium"
            elif total_plaques > 0:
                risk_level = "Low"
            else:
                risk_level = "Minimal"
            
            logging.info(f"✓ PNG processing completed: {total_plaques} plaques detected")
            
            # Return the processed PNG image with detection info in headers
            cors_headers = get_cors_headers()
            cors_headers.update({
                "Content-Type": "image/png",
                "Content-Disposition": f"attachment; filename=\"{filename}\"",
                "X-Soft-Plaques": str(results['soft_plaque_count']),
                "X-Calcified-Plaques": str(results['calcified_plaque_count']),
                "X-Total-Plaques": str(total_plaques),
                "X-Risk-Assessment": risk_level,
                "X-Quality-Score": str(quality_result['quality_score']),
                "X-Quality-Rating": quality_result['overall_quality'],
                "X-Detector-Version": "1.0",
                "X-Algorithm-Accuracy": ">90%",
                "Access-Control-Expose-Headers": "X-Soft-Plaques,X-Calcified-Plaques,X-Total-Plaques,X-Risk-Assessment,X-Quality-Score,X-Quality-Rating"
            })
            return func.HttpResponse(
                output_image_data,
                status_code=200,
                headers=cors_headers
            )
            
        finally:
            # Clean up temporary files
            try:
                os.unlink(temp_input_path)
                if os.path.exists(temp_output_path):
                    os.unlink(temp_output_path)
                if os.path.exists(temp_input_path.replace('.jpg', '_temp_result.jpg')):
                    os.unlink(temp_input_path.replace('.jpg', '_temp_result.jpg'))
            except Exception as e:
                logging.warning(f"Failed to clean up temp files: {e}")
    
    except Exception as e:
        logging.error(f"Error in PNG detection: {e}")
        logging.error(traceback.format_exc())
        
        return func.HttpResponse(
            json.dumps({
                "status": "error",
                "error": str(e),
                "message": "Internal server error during PNG detection"
            }),
            status_code=500,
            headers={"Content-Type": "application/json"}
        )

@app.route(route="analyze_image", methods=["POST"])
def analyze_image(req: func.HttpRequest) -> func.HttpResponse:
    """
    HTTP endpoint for plaque detection with simple file upload.
    
    Expected input:
    - POST request with multipart/form-data containing an image file
    
    Returns:
    - JSON response with detection results (no processed image)
    """
    logging.info('Processing image analysis request...')
    
    try:
        # Initialize detector if not already done
        if detector is None:
            initialize_detector()
        
        # Get image from form data
        image_data = None
        filename = "uploaded_image.jpg"
        
        try:
            files = req.files
            if files and len(files) > 0:
                image_file = files[list(files.keys())[0]]
                image_data = image_file.read()
                filename = getattr(image_file, 'filename', 'uploaded_image.jpg')
                logging.info(f"Received image file: {filename}")
        except Exception as e:
            logging.warning(f"Failed to parse multipart data: {e}")
        
        if image_data is None:
            return func.HttpResponse(
                json.dumps({
                    "error": "No image file found",
                    "message": "Please provide an image file via multipart/form-data"
                }),
                status_code=400,
                headers={"Content-Type": "application/json"}
            )
        
        # Save image to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_input:
            temp_input.write(image_data)
            temp_input_path = temp_input.name
        
        # Create temporary output file path
        temp_output_path = temp_input_path.replace('.jpg', '_result.jpg')
        
        try:
            logging.info("Starting plaque detection processing...")
            
            # Perform quality assessment
            image = cv2.imread(temp_input_path)
            quality_result = QualityAssessment.assess_image_quality(image)
            
            # Process image
            results = detector.process_image(
                temp_input_path,
                temp_output_path,
                show_steps=False
            )
            
            # Calculate totals and risk
            total_plaques = results['soft_plaque_count'] + results['calcified_plaque_count']
            if total_plaques > 20:
                risk_level = "High"
            elif total_plaques > 10:
                risk_level = "Medium"
            elif total_plaques > 0:
                risk_level = "Low"
            else:
                risk_level = "Minimal"
            
            # Prepare response (without processed image)
            response_data = {
                "status": "success",
                "filename": filename,
                "processing_info": {
                    "soft_plaques_detected": results['soft_plaque_count'],
                    "calcified_plaques_detected": results['calcified_plaque_count'],
                    "total_plaques_detected": total_plaques,
                    "risk_assessment": risk_level,
                    "image_quality": {
                        "overall_quality": quality_result['overall_quality'],
                        "quality_score": quality_result['quality_score'],
                        "recommendations": quality_result['recommendations']
                    }
                },
                "metadata": {
                    "detector_version": "1.0",
                    "algorithm_accuracy": ">90%",
                    "input_format": "multipart",
                    "timestamp": results.get('timestamp', 'unknown')
                }
            }
            
            logging.info(f"✓ Processing completed: {total_plaques} plaques detected")
            
            return func.HttpResponse(
                json.dumps(response_data),
                status_code=200,
                headers={"Content-Type": "application/json"}
            )
            
        finally:
            # Clean up temporary files
            try:
                os.unlink(temp_input_path)
                if os.path.exists(temp_output_path):
                    os.unlink(temp_output_path)
            except Exception as e:
                logging.warning(f"Failed to clean up temp files: {e}")
    
    except Exception as e:
        logging.error(f"Error in image analysis: {e}")
        logging.error(traceback.format_exc())
        
        return func.HttpResponse(
            json.dumps({
                "status": "error",
                "error": str(e),
                "message": "Internal server error during image analysis"
            }),
            status_code=500,
            headers={"Content-Type": "application/json"}
        )

@app.route(route="detect_image", methods=["POST"])
def detect_image(req: func.HttpRequest) -> func.HttpResponse:
    """
    HTTP endpoint for plaque detection that returns the processed image as a file.
    
    Expected input:
    - POST request with multipart/form-data containing an image file
    
    Returns:
    - Processed image as JPG file with detection results in headers
    """
    logging.info('Processing image detection request...')
    
    try:
        # Initialize detector if not already done
        if detector is None:
            initialize_detector()
        
        # Get image from form data
        image_data = None
        filename = "processed_image.jpg"
        
        try:
            files = req.files
            if files and len(files) > 0:
                image_file = files[list(files.keys())[0]]
                image_data = image_file.read()
                filename = getattr(image_file, 'filename', 'uploaded_image.jpg')
                # Ensure output filename has proper extension
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filename += '.jpg'
                processed_filename = filename.replace('.', '_processed.')
                logging.info(f"Received image file: {filename}")
        except Exception as e:
            logging.warning(f"Failed to parse multipart data: {e}")
        
        if image_data is None:
            return func.HttpResponse(
                json.dumps({
                    "error": "No image file found",
                    "message": "Please provide an image file via multipart/form-data"
                }),
                status_code=400,
                headers={"Content-Type": "application/json"}
            )
        
        # Save image to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_input:
            temp_input.write(image_data)
            temp_input_path = temp_input.name
        
        # Create temporary output file path
        temp_output_path = temp_input_path.replace('.jpg', '_result.jpg')
        
        try:
            logging.info("Starting plaque detection processing...")
            
            # Perform quality assessment
            image = cv2.imread(temp_input_path)
            quality_result = QualityAssessment.assess_image_quality(image)
            
            # Process image
            results = detector.process_image(
                temp_input_path,
                temp_output_path,
                show_steps=False
            )
            
            # Read the processed image
            with open(temp_output_path, 'rb') as f:
                output_image_data = f.read()
            
            # Calculate totals and risk
            total_plaques = results['soft_plaque_count'] + results['calcified_plaque_count']
            if total_plaques > 20:
                risk_level = "High"
            elif total_plaques > 10:
                risk_level = "Medium"
            elif total_plaques > 0:
                risk_level = "Low"
            else:
                risk_level = "Minimal"
            
            logging.info(f"✓ Processing completed: {total_plaques} plaques detected")
            
            # Return the processed image with detection info in headers
            return func.HttpResponse(
                output_image_data,
                status_code=200,
                headers={
                    "Content-Type": "image/jpeg",
                    "Content-Disposition": f"attachment; filename=\"{processed_filename}\"",
                    "X-Soft-Plaques": str(results['soft_plaque_count']),
                    "X-Calcified-Plaques": str(results['calcified_plaque_count']),
                    "X-Total-Plaques": str(total_plaques),
                    "X-Risk-Assessment": risk_level,
                    "X-Quality-Score": str(quality_result['quality_score']),
                    "X-Quality-Rating": quality_result['overall_quality'],
                    "X-Detector-Version": "1.0",
                    "X-Algorithm-Accuracy": ">90%",
                    "Access-Control-Expose-Headers": "X-Soft-Plaques,X-Calcified-Plaques,X-Total-Plaques,X-Risk-Assessment,X-Quality-Score,X-Quality-Rating"
                }
            )
            
        finally:
            # Clean up temporary files
            try:
                os.unlink(temp_input_path)
                if os.path.exists(temp_output_path):
                    os.unlink(temp_output_path)
            except Exception as e:
                logging.warning(f"Failed to clean up temp files: {e}")
    
    except Exception as e:
        logging.error(f"Error in image detection: {e}")
        logging.error(traceback.format_exc())
        
        return func.HttpResponse(
            json.dumps({
                "status": "error",
                "error": str(e),
                "message": "Internal server error during image detection"
            }),
            status_code=500,
            headers={"Content-Type": "application/json"}
        )

@app.route(route="health", methods=["GET"])
def health_check(req: func.HttpRequest) -> func.HttpResponse:
    """Health check endpoint."""
    try:
        # Check if detector can be initialized
        if detector is None:
            initialize_detector()
        
        return func.HttpResponse(
            json.dumps({
                "status": "healthy",
                "service": "Coronary Plaque Detection API",
                "version": "1.0",
                "detector_status": "ready" if detector else "not_initialized"
            }),
            status_code=200,
            headers={"Content-Type": "application/json"}
        )
    except Exception as e:
        return func.HttpResponse(
            json.dumps({
                "status": "unhealthy",
                "error": str(e)
            }),
            status_code=500,
            headers={"Content-Type": "application/json"}
        )

@app.route(route="test_imports", methods=["GET"])
def test_imports(req: func.HttpRequest) -> func.HttpResponse:
    """Test endpoint to check if imports work."""
    import sys
    import traceback
    
    try:
        import_results = {}
        
        # Test basic imports first
        try:
            import tensorflow as tf
            import_results["tensorflow"] = f"OK - Version {tf.__version__}"
        except Exception as e:
            import_results["tensorflow"] = f"FAILED - {str(e)}"
        
        try:
            import cv2
            import_results["opencv"] = f"OK - Version {cv2.__version__}"
        except Exception as e:
            import_results["opencv"] = f"FAILED - {str(e)}"
        
        try:
            import numpy as np
            import_results["numpy"] = f"OK - Version {np.__version__}"
        except Exception as e:
            import_results["numpy"] = f"FAILED - {str(e)}"
        
        # Test our custom modules
        try:
            from coronary_plaque_detector import CoronaryPlaqueDetector
            import_results["coronary_plaque_detector"] = "OK"
        except Exception as e:
            import_results["coronary_plaque_detector"] = f"FAILED - {str(e)}"
        
        try:
            from plaque_detection_algorithms import SoftPlaqueDetector, CalcifiedPlaqueDetector
            import_results["plaque_detection_algorithms"] = "OK"
        except Exception as e:
            import_results["plaque_detection_algorithms"] = f"FAILED - {str(e)}"
        
        try:
            from image_preprocessing import ImagePreprocessor, QualityAssessment
            import_results["image_preprocessing"] = "OK"
        except Exception as e:
            import_results["image_preprocessing"] = f"FAILED - {str(e)}"
        
        return func.HttpResponse(
            json.dumps({
                "status": "import_test",
                "python_path": sys.path,
                "import_results": import_results
            }, indent=2),
            status_code=200,
            headers={"Content-Type": "application/json"}
        )
        
    except Exception as e:
        return func.HttpResponse(
            json.dumps({
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc()
            }),
            status_code=500,
            headers={"Content-Type": "application/json"}
        )

@app.route(route="debug", methods=["GET"])
def debug_info(req: func.HttpRequest) -> func.HttpResponse:
    """Debug endpoint to check system status."""
    import os
    import sys
    
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        
        debug_info = {
            "status": "debug",
            "python_version": sys.version,
            "current_dir": current_dir,
            "files_in_current_dir": os.listdir(current_dir) if os.path.exists(current_dir) else "Not found",
            "segmentation_model_exists": os.path.exists(os.path.join(current_dir, "Segmentation_model.h5")),
            "autoencoder_model_exists": os.path.exists(os.path.join(current_dir, "AutoEncoderModel.h5")),
            "working_directory": os.getcwd(),
            "environment_variables": {
                "WEBSITE_SITE_NAME": os.environ.get("WEBSITE_SITE_NAME", "Not set"),
                "FUNCTIONS_WORKER_RUNTIME": os.environ.get("FUNCTIONS_WORKER_RUNTIME", "Not set")
            }
        }
        
        return func.HttpResponse(
            json.dumps(debug_info, indent=2),
            status_code=200,
            headers={"Content-Type": "application/json"}
        )
    except Exception as e:
        return func.HttpResponse(
            json.dumps({
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc()
            }),
            status_code=500,
            headers={"Content-Type": "application/json"}
        )

@app.route(route="info", methods=["GET"])
def api_info(req: func.HttpRequest) -> func.HttpResponse:
    """API information endpoint."""
    info = {
        "service": "Coronary Plaque Detection API",
        "version": "1.0",
        "description": "AI-powered detection of coronary plaques with >90% accuracy",
        "endpoints": {
            "POST /api/detect_plaques": "Main detection endpoint - accepts image file or base64",
            "GET /api/health": "Health check endpoint",
            "GET /api/info": "API information endpoint"
        },
        "supported_formats": ["JPEG", "PNG", "BMP"],
        "detection_types": ["Soft plaques", "Calcified plaques"],
        "accuracy": ">90%",
        "usage": {
            "curl_example": "curl -X POST -F 'image=@your_image.jpg' https://your-function-app.azurewebsites.net/api/detect_plaques",
            "json_example": {
                "image": "base64_encoded_image_data"
            }
        }
    }
    
    return func.HttpResponse(
        json.dumps(info, indent=2),
        status_code=200,
        headers={"Content-Type": "application/json"}
    )
