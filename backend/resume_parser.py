import spacy
import PyPDF2
import docx
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

class ResumeParser:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        
        # Expanded skills database for all domains
        self.skills_database = {
            'technical': [
                'python', 'java', 'javascript', 'html', 'css', 'react', 'node.js',
                'sql', 'mongodb', 'machine learning', 'deep learning', 'tensorflow',
                'data analysis', 'pandas', 'numpy', 'git', 'docker', 'aws', 'c++',
                'php', 'angular', 'vue', 'django', 'flask', 'spring', 'linux'
            ],
            'management': [
                'project management', 'team leadership', 'strategic planning', 
                'budget management', 'stakeholder management', 'agile', 'scrum',
                'risk management', 'resource allocation', 'performance management'
            ],
            'marketing': [
                'digital marketing', 'seo', 'social media marketing', 'content marketing',
                'google analytics', 'email marketing', 'market research', 'brand management',
                'campaign management', 'customer acquisition'
            ],
            'finance': [
                'financial analysis', 'accounting', 'financial modeling', 'risk assessment',
                'investment analysis', 'quickbooks', 'sap', 'tax preparation', 'auditing',
                'budget forecasting'
            ],
            'design': [
                'ui/ux design', 'adobe photoshop', 'illustrator', 'figma', 'sketch',
                'wireframing', 'prototyping', 'user research', 'visual design',
                'graphic design'
            ],
            'soft_skills': [
                'communication', 'teamwork', 'leadership', 'problem solving',
                'time management', 'creativity', 'adaptability', 'critical thinking',
                'negotiation', 'presentation'
            ]
        }
    
    def detect_resume_type(self, text):
        """Automatically detect resume type based on content"""
        text_lower = text.lower()
        
        scores = {
            'technical': 0,
            'management': 0,
            'marketing': 0,
            'finance': 0,
            'design': 0
        }
        
        # Score based on keyword presence
        for skill_type, skills in self.skills_database.items():
            if skill_type != 'soft_skills':
                for skill in skills:
                    if skill in text_lower:
                        scores[skill_type] += 1
        
        # Additional domain-specific keywords
        tech_keywords = ['developer', 'engineer', 'programming', 'software', 'code']
        management_keywords = ['manager', 'director', 'lead', 'supervisor', 'team']
        marketing_keywords = ['marketing', 'campaign', 'brand', 'seo', 'social media']
        finance_keywords = ['finance', 'accounting', 'financial', 'audit', 'tax']
        design_keywords = ['design', 'ui/ux', 'graphic', 'creative', 'visual']
        
        for keyword in tech_keywords:
            if keyword in text_lower:
                scores['technical'] += 2
                
        for keyword in management_keywords:
            if keyword in text_lower:
                scores['management'] += 2
                
        for keyword in marketing_keywords:
            if keyword in text_lower:
                scores['marketing'] += 2
                
        for keyword in finance_keywords:
            if keyword in text_lower:
                scores['finance'] += 2
                
        for keyword in design_keywords:
            if keyword in text_lower:
                scores['design'] += 2
        
        # Return the type with highest score
        detected_type = max(scores, key=scores.get)
        return detected_type if scores[detected_type] > 0 else 'general'
    
    def extract_skills_by_domain(self, text, domain):
        """Extract skills specific to detected domain"""
        doc = self.nlp(text.lower())
        
        # NER skills
        ner_skills = []
        for ent in doc.ents:
            if ent.label_ in ["ORG", "PRODUCT", "GPE"]:
                ner_skills.append(ent.text)
        
        # Domain-specific skills
        domain_skills = []
        for skill in self.skills_database.get(domain, []):
            if skill in text.lower():
                domain_skills.append(skill)
        
        # Soft skills
        soft_skills = []
        for skill in self.skills_database['soft_skills']:
            if skill in text.lower():
                soft_skills.append(skill)
        
        # All technical skills (across domains)
        all_technical = []
        for domain_type in ['technical', 'management', 'marketing', 'finance', 'design']:
            for skill in self.skills_database[domain_type]:
                if skill in text.lower():
                    all_technical.append(skill)
        
        return {
            'domain_specific_skills': list(set(domain_skills)),
            'soft_skills': list(set(soft_skills)),
            'ner_skills': list(set(ner_skills)),
            'all_technical_skills': list(set(all_technical)),
            'detected_domain': domain
        }
    
    def extract_experience(self, text):
        """Enhanced experience extraction"""
        experience_patterns = [
            r'(\d+)\s*years?',
            r'experience.*?(\d+)',
            r'(\d+)\+?\s*years?.*?experience',
            r'(\d+)\s*yr',
            r'(\d+)\s*years?\s*.*?exp'
        ]
        
        experience = None
        for pattern in experience_patterns:
            matches = re.findall(pattern, text.lower())
            if matches:
                # Take the highest number found
                numbers = [int(match) for match in matches if match.isdigit()]
                if numbers:
                    experience = max(numbers)
                    break
        
        return experience
    
    def extract_education(self, text):
        """Extract education information"""
        education_keywords = [
            'bachelor', 'master', 'phd', 'mba', 'btech', 'mtech', 
            'degree', 'diploma', 'certification', 'university', 'college'
        ]
        
        education_info = []
        lines = text.split('\n')
        
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in education_keywords):
                education_info.append(line.strip())
        
        return education_info[:3]  # Return top 3 education entries
    
    def parse_resume(self, file):
        """Enhanced main parsing function"""
        filename = file.filename.lower()
        
        # Extract text
        if filename.endswith('.pdf'):
            text = self.extract_text_from_pdf(file)
        elif filename.endswith('.docx'):
            text = self.extract_text_from_docx(file)
        else:
            return {"error": "Unsupported file format"}
        
        # Detect resume type
        resume_type = self.detect_resume_type(text)
        
        # Extract information
        skills = self.extract_skills_by_domain(text, resume_type)
        experience = self.extract_experience(text)
        education = self.extract_education(text)
        
        return {
            'text': text[:500] + "..." if len(text) > 500 else text,
            'skills': skills,
            'experience_years': experience,
            'education': education,
            'resume_type': resume_type,
            'word_count': len(text.split()),
            'character_count': len(text)
        }
    
    # Keep the existing file extraction methods
    def extract_text_from_pdf(self, pdf_file):
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text
        except Exception as e:
            return f"Error reading PDF: {str(e)}"
    
    def extract_text_from_docx(self, docx_file):
        try:
            doc = docx.Document(docx_file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            return f"Error reading DOCX: {str(e)}"