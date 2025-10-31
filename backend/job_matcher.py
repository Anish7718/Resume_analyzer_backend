import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
import joblib
import os
import pickle

class JobMatcher:
    def __init__(self):
        # Job roles definition
        self.job_roles = {
            'software_developer': {
                'domain': 'technical',
                'required_skills': ['python', 'java', 'javascript', 'sql', 'git', 'html', 'css'],
                'weight': 0.7
            },
            'data_scientist': {
                'domain': 'technical', 
                'required_skills': ['python', 'machine learning', 'sql', 'data analysis', 'pandas', 'statistics'],
                'weight': 0.8
            },
            'web_developer': {
                'domain': 'technical',
                'required_skills': ['javascript', 'html', 'css', 'react', 'node.js', 'git'],
                'weight': 0.6
            },
            'project_manager': {
                'domain': 'management',
                'required_skills': ['project management', 'team leadership', 'agile', 'scrum', 'communication'],
                'weight': 0.7
            },
            'digital_marketer': {
                'domain': 'marketing', 
                'required_skills': ['digital marketing', 'seo', 'social media marketing', 'google analytics'],
                'weight': 0.6
            },
            'financial_analyst': {
                'domain': 'finance',
                'required_skills': ['financial analysis', 'financial modeling', 'excel', 'accounting'],
                'weight': 0.7
            },
            'ui_ux_designer': {
                'domain': 'design',
                'required_skills': ['ui/ux design', 'figma', 'wireframing', 'user research'],
                'weight': 0.7
            }
        }
        
        self.job_list = list(self.job_roles.keys())
        self.vectorizer = None
        self.model = None
        self.is_trained = False
        
        # Load pre-trained components
        self._load_pretrained_components()
    
    def _load_pretrained_components(self):
        """Load pre-trained model and vectorizer"""
        try:
            # Load vectorizer
            if os.path.exists('models/tfidf_vectorizer.pkl'):
                with open('models/tfidf_vectorizer.pkl', 'rb') as f:
                    self.vectorizer = pickle.load(f)
                print("✅ Pre-trained vectorizer loaded")
            else:
                # Create a basic vectorizer as fallback
                self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
                print("⚠️  Using fallback vectorizer")
            
            # Load model
            if os.path.exists('models/job_matcher_model.h5'):
                self.model = load_model('models/job_matcher_model.h5')
                self.is_trained = True
                print("✅ Pre-trained neural network model loaded")
            else:
                print("ℹ️  Using rule-based matching (pre-trained model not available)")
                
        except Exception as e:
            print(f"❌ Error loading pre-trained components: {e}")
            self._initialize_fallback()
    
    def _initialize_fallback(self):
        """Initialize fallback components"""
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.is_trained = False
        print("🔧 Fallback components initialized")
    
    def calculate_skill_match(self, user_skills, job_role):
        """Calculate skill matching score"""
        if job_role not in self.job_roles:
            return {'match_score': 0, 'matched_skills': [], 'missing_skills': []}
            
        required_skills = self.job_roles[job_role]['required_skills']
        
        user_skills_lower = [skill.lower() for skill in user_skills]
        required_skills_lower = [skill.lower() for skill in required_skills]
        
        # Calculate matching score
        matched_skills = []
        for req_skill in required_skills_lower:
            for user_skill in user_skills_lower:
                if req_skill in user_skill or user_skill in req_skill:
                    matched_skills.append(req_skill)
                    break
        
        match_score = len(matched_skills) / len(required_skills) if required_skills else 0
        
        return {
            'match_score': round(match_score * 100, 2),
            'matched_skills': matched_skills,
            'missing_skills': list(set(required_skills_lower) - set(matched_skills))
        }
    
    def neural_network_match(self, text):
        """Use neural network for prediction"""
        if not self.is_trained or self.vectorizer is None:
            return self._rule_based_fallback(text)
        
        try:
            # Transform text to features
            tfidf_matrix = self.vectorizer.transform([text])
            features = tfidf_matrix.toarray()
            
            # Get predictions
            predictions = self.model.predict(features, verbose=0)
            
            # Convert to scores dictionary
            scores = {}
            for i, job in enumerate(self.job_list):
                scores[job] = float(predictions[0][i] * 100)
            
            return scores
            
        except Exception as e:
            print(f"⚠️  Neural network prediction failed: {e}")
            return self._rule_based_fallback(text)
    
    def _rule_based_fallback(self, text):
        """Fallback to rule-based scoring"""
        scores = {}
        # Simple rule-based scoring based on keyword presence
        for job, info in self.job_roles.items():
            score = 0
            for skill in info['required_skills']:
                if skill in text.lower():
                    score += 15  # 15% per matching skill
            scores[job] = min(100, score)
        return scores
    
    def get_recommendations(self, resume_data):
        """Get job recommendations"""
        user_skills = resume_data['skills']['all_technical_skills'] + resume_data['skills']['soft_skills']
        resume_text = resume_data['text']
        resume_domain = resume_data['resume_type']
        
        recommendations = {}
        
        # Get neural network predictions
        nn_scores = self.neural_network_match(resume_text)
        
        # Calculate matches for each job role
        for role in self.job_roles.keys():
            # Skill matching
            match_result = self.calculate_skill_match(user_skills, role)
            
            # Domain bonus
            domain_bonus = 10 if self.job_roles[role]['domain'] == resume_domain else 0
            
            # Combine scores
            nn_score = nn_scores.get(role, match_result['match_score'])
            final_score = min(100, (match_result['match_score'] * 0.6 + nn_score * 0.4) + domain_bonus)
            
            recommendations[role] = {
                'skill_match_score': match_result['match_score'],
                'neural_network_score': nn_score,
                'domain_bonus': domain_bonus,
                'matched_skills': match_result['matched_skills'],
                'missing_skills': match_result['missing_skills'],
                'final_score': final_score,
                'domain': self.job_roles[role]['domain']
            }
        
        # Sort by final score
        return dict(sorted(
            recommendations.items(), 
            key=lambda x: x[1]['final_score'], 
            reverse=True
        ))
    
    def get_domain_specific_roles(self, domain):
        """Get job roles specific to resume domain"""
        return {role: info for role, info in self.job_roles.items() if info['domain'] == domain}
    
    def get_improvement_suggestions(self, resume_data, target_role):
        """Get personalized improvement suggestions"""
        user_skills = resume_data['skills']['all_technical_skills'] + resume_data['skills']['soft_skills']
        match_result = self.calculate_skill_match(user_skills, target_role)
        
        suggestions = []
        
        if match_result['missing_skills']:
            suggestions.append({
                'type': 'skill_gap',
                'message': f"Develop these skills for {target_role.replace('_', ' ').title()}:",
                'skills': match_result['missing_skills'][:3]
            })
        
        target_domain = self.job_roles[target_role]['domain']
        if resume_data['resume_type'] != target_domain:
            suggestions.append({
                'type': 'domain_switch',
                'message': f"Transitioning from {resume_data['resume_type']} to {target_domain}",
                'advice': f"Highlight transferable skills and consider relevant certifications"
            })
        
        if not resume_data.get('experience_years'):
            suggestions.append({
                'type': 'experience',
                'message': "Add specific work experience details",
                'advice': "Include project achievements and quantifiable results"
            })
        
        return suggestions