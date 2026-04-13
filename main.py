from flask import Flask, render_template, request, send_from_directory, jsonify
from keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import google.generativeai as genai

# ==============================
# Initialize Flask app
# ==============================
app = Flask(__name__)

# ==============================
# Google Gemini API Configuration
# ==============================
# Set your Google Gemini API key here or use environment variable
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', '')

# Configure Gemini if API key is provided
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-pro')

# ==============================
# Get base directory
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================
# Define possible model paths
# ==============================
model_paths = [
    os.path.join(BASE_DIR, "MRI", "fixed_model.h5"),
    os.path.join(BASE_DIR, "MRI", "model.h5"),
    os.path.join(BASE_DIR, "MRI", "model_converted.keras")
]

tumor_model = None

# Try loading model from available files
for path in model_paths:
    if os.path.exists(path):
        try:
            tumor_model = load_model(path, compile=False)
            print(f"✅ Model loaded successfully from: {path}")
            break
        except Exception as e:
            print(f"❌ Failed to load model from {path}: {e}")

# If no model loaded
if tumor_model is None:
    raise FileNotFoundError("❌ No valid model file found in MRI folder.")

# ==============================
# Class labels
# ==============================
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# ==============================
# Upload folder setup
# ==============================
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# ==============================
# Prediction function
# ==============================
def predict_tumor(image_path):

    IMAGE_SIZE = 128

    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))

    img_array = img_to_array(img) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    predictions = tumor_model.predict(img_array)

    predicted_class_index = np.argmax(predictions, axis=1)[0]

    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score


# ==============================
# Medicine chatbot function
# ==============================
def get_medicine_response(user_message):
    """Get response from Google Gemini API for medicine-related queries"""
    
    if not GOOGLE_API_KEY:
        return "⚠️ API key not configured. Please set GOOGLE_API_KEY environment variable or add your API key in main.py."
    
    try:
        # Medicine-focused prompt
        prompt = f"""You are a medical information assistant. Please provide accurate, helpful information about medicine and health-related queries. 

If the question is not related to medicine, health, or medical conditions, politely redirect back to medical topics.

User question: {user_message}

Provide a clear, informative response about medicine, drugs, dosages, side effects, or medical conditions. Always include a disclaimer that this is not medical advice and users should consult a healthcare professional."""

        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        return f"⚠️ Error getting response: {str(e)}. Please try again."


# ==============================
# Main route
# ==============================
@app.route('/', methods=['GET', 'POST'])
def index():

    if request.method == 'POST':

        file = request.files.get('file')

        if file:

            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)

            file.save(file_location)

            result, confidence = predict_tumor(file_location)

            return render_template(
                'index.html',
                result=result,
                confidence=f"{confidence*100:.2f}%",
                file_path=f'/uploads/{file.filename}'
            )

    return render_template('index.html', result=None)


# ==============================
# Chatbot API route
# ==============================
@app.route('/api/chat', methods=['POST'])
def chat():
    """API endpoint for chatbot"""
    data = request.get_json()
    user_message = data.get('message', '')
    
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400
    
    response = get_medicine_response(user_message)
    return jsonify({'response': response})


# ==============================
# Check API status
# ==============================
@app.route('/api/status', methods=['GET'])
def api_status():
    """Check if API is configured"""
    return jsonify({
        'configured': bool(GOOGLE_API_KEY),
        'message': 'API ready' if GOOGLE_API_KEY else 'API key required'
    })


# ==============================
# Serve uploaded images
# ==============================
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):

    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# ==============================
# Run Flask
# ==============================
if __name__ == '__main__':

    print("🚀 Starting Flask App...")
    print("📊 Tumor Detection Model: Ready")
    print("💊 Medicine Chatbot: " + ("Ready" if GOOGLE_API_KEY else "API Key Required"))
    
    app.run(debug=True)
