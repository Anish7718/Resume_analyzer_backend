# train_model.py - FIXED VERSION
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import pickle
import os

def create_comprehensive_training_data():
    """Create better training data with more vocabulary"""
    training_data = []
    
    # Technical domain samples
    technical_samples = [
        'python java javascript sql html css react nodejs git docker aws machine learning data analysis pandas numpy tensorflow deep learning artificial intelligence',
        'python machine learning sql data analysis statistics pandas numpy scikit learn jupyter notebook data visualization matplotlib seaborn',
        'javascript html css react angular vue nodejs express mongodb mysql rest api git web development frontend backend',
        'java spring hibernate sql mysql oracle microservices docker kubernetes aws jenkins maven gradle',
        'c c++ python data structures algorithms operating systems computer networks database management system',
        'php mysql javascript html css laravel codeigniter wordpress web development',
        'swift objective c ios development xcode cocoa touch core data firebase',
        'kotlin java android development android studio xml firebase material design'
    ]
    
    # Management domain samples
    management_samples = [
        'project management team leadership agile scrum kanban risk management resource allocation stakeholder management strategic planning',
        'product management market research user experience business strategy data analysis customer development product roadmap',
        'team management performance management conflict resolution communication skills decision making problem solving',
        'program management portfolio management budget management timeline delivery quality assurance',
        'business analysis requirements gathering process improvement change management documentation'
    ]
    
    # Marketing domain samples  
    marketing_samples = [
        'digital marketing seo sem social media marketing content marketing email marketing google analytics',
        'brand management market research advertising campaign management customer engagement marketing strategy',
        'content creation copywriting social media management influencer marketing video marketing',
        'market analysis competitor research customer segmentation pricing strategy'
    ]
    
    # Finance domain samples
    finance_samples = [
        'financial analysis accounting financial modeling excel quickbooks sap risk assessment investment analysis',
        'accounting bookkeeping tax preparation auditing financial reporting budget forecasting',
        'investment banking portfolio management equity research financial markets derivatives',
        'corporate finance mergers acquisitions financial planning analysis'
    ]
    
    # Design domain samples
    design_samples = [
        'ui ux design figma sketch adobe photoshop illustrator wireframing prototyping user research',
        'graphic design visual design branding typography layout design print design',
        'user experience design usability testing interaction design information architecture',
        'web design mobile design responsive design css html javascript'
    ]
    
    # Create training data with labels
    # Technical roles: [1,0,0,0,0,0,0] for software_developer, [0,1,0,0,0,0,0] for data_scientist, etc.
    job_roles = ['software_developer', 'data_scientist', 'web_developer', 'project_manager', 'digital_marketer', 'financial_analyst', 'ui_ux_designer']
    
    # Add technical samples
    for i, sample in enumerate(technical_samples):
        label = [0] * len(job_roles)
        if i < 3:  # First 3 are software developers
            label[0] = 1
        elif i < 5:  # Next 2 are data scientists
            label[1] = 1
        else:  # Rest are web developers
            label[2] = 1
        training_data.append({'text': sample, 'target': label})
    
    # Add management samples
    for sample in management_samples:
        label = [0] * len(job_roles)
        label[3] = 1  # project_manager
        training_data.append({'text': sample, 'target': label})
    
    # Add marketing samples
    for sample in marketing_samples:
        label = [0] * len(job_roles)
        label[4] = 1  # digital_marketer
        training_data.append({'text': sample, 'target': label})
    
    # Add finance samples
    for sample in finance_samples:
        label = [0] * len(job_roles)
        label[5] = 1  # financial_analyst
        training_data.append({'text': sample, 'target': label})
    
    # Add design samples
    for sample in design_samples:
        label = [0] * len(job_roles)
        label[6] = 1  # ui_ux_designer
        training_data.append({'text': sample, 'target': label})
    
    return training_data

def train_and_save_model():
    """Train model once and save it"""
    print("🚀 Training AI model...")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Create comprehensive training data
    training_data = create_comprehensive_training_data()
    
    # Prepare features and labels
    texts = [item['text'] for item in training_data]
    labels = np.array([item['target'] for item in training_data])
    
    print(f"📊 Training with {len(texts)} samples")
    print(f"🎯 Number of classes: {labels.shape[1]}")
    
    # Fit TF-IDF vectorizer with proper configuration
    vectorizer = TfidfVectorizer(
        max_features=1000,           # Ensure we get 1000 features
        stop_words='english',
        lowercase=True,
        ngram_range=(1, 2),          # Use both single words and phrases
        min_df=1,                    # Include words that appear at least once
        max_df=0.8                   # Exclude words that appear in more than 80% of documents
    )
    
    print("🔧 Fitting TF-IDF vectorizer...")
    tfidf_matrix = vectorizer.fit_transform(texts)
    features = tfidf_matrix.toarray()
    
    print(f"✅ TF-IDF features shape: {features.shape}")
    print(f"✅ Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Build the model
    print("🔧 Building neural network...")
    model = Sequential([
        Dense(128, activation='relu', input_shape=(features.shape[1],)),  # Dynamic input shape
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(labels.shape[1], activation='softmax')  # Dynamic output shape
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("🧠 Model architecture:")
    model.summary()
    
    # Train the model
    print("🎯 Starting training...")
    history = model.fit(
        features, 
        labels,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        verbose=1,
        shuffle=True
    )
    
    # Evaluate the model
    train_loss, train_accuracy = model.evaluate(features, labels, verbose=0)
    print(f"✅ Final Training Accuracy: {train_accuracy:.2%}")
    
    # Save the trained components
    print("💾 Saving model...")
    
    # Save vectorizer
    with open('models/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    
    # Save model
    model.save('models/job_matcher_model.h5')
    
    # Save vocabulary info
    vocab_info = {
        'vocabulary_size': len(vectorizer.vocabulary_),
        'feature_names': vectorizer.get_feature_names_out()[:10]  # First 10 features
    }
    
    with open('models/vocab_info.pkl', 'wb') as f:
        pickle.dump(vocab_info, f)
    
    print("🎉 Model training completed and saved!")
    print("📁 Saved files:")
    print("   - models/tfidf_vectorizer.pkl")
    print("   - models/job_matcher_model.h5") 
    print("   - models/vocab_info.pkl")
    print(f"   - Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"   - Training accuracy: {train_accuracy:.2%}")

if __name__ == '__main__':
    train_and_save_model()