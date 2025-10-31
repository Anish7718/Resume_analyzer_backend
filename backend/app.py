from flask import Flask, request, jsonify
from flask_cors import CORS
from resume_parser import ResumeParser
from job_matcher import JobMatcher
import os
import time

app = Flask(__name__)
CORS(app)

# Initialize components ONCE at startup
print("🚀 Initializing AI Resume Analyzer...")
start_time = time.time()

resume_parser = ResumeParser()
job_matcher = JobMatcher()

init_time = time.time() - start_time
print(f"✅ AI Components loaded in {init_time:.2f} seconds")

@app.route('/')
def home():
    return jsonify({
        "message": "AI Resume Analyzer API", 
        "status": "running",
        "init_time": f"{init_time:.2f}s",
        "model_ready": job_matcher.is_trained
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy", 
        "message": "API is working!",
        "model_status": "pre-trained" if job_matcher.is_trained else "rule-based"
    })

@app.route('/api/analyze-resume', methods=['POST'])
def analyze_resume():
    start_time = time.time()
    
    try:
        if 'resume' not in request.files:
            return jsonify({"error": "No resume file uploaded"}), 400
        
        resume_file = request.files['resume']
        
        if resume_file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Parse resume - FAST
        resume_data = resume_parser.parse_resume(resume_file)
        
        if 'error' in resume_data:
            return jsonify(resume_data), 400
        
        # Get job recommendations - FAST (using pre-trained model)
        recommendations = job_matcher.get_recommendations(resume_data)
        
        # Get improvement suggestions
        top_role = list(recommendations.keys())[0] if recommendations else 'software_developer'
        suggestions = job_matcher.get_improvement_suggestions(resume_data, top_role)
        
        processing_time = time.time() - start_time
        
        response = {
            "success": True,
            "processing_time": f"{processing_time:.2f}s",
            "model_used": "neural_network" if job_matcher.is_trained else "rule_based",
            "resume_analysis": resume_data,
            "job_recommendations": recommendations,
            "improvement_suggestions": suggestions,
            "top_recommended_role": top_role
        }
        
        print(f"📊 Analysis completed in {processing_time:.2f} seconds")
        
        return jsonify(response)
    
    except Exception as e:
        processing_time = time.time() - start_time
        print(f"❌ Analysis failed after {processing_time:.2f}s: {e}")
        return jsonify({"error": str(e), "success": False}), 500

if __name__ == '__main__':
    print("🌐 Starting Flask server...")
    app.run(debug=True, port=5000, host='0.0.0.0')