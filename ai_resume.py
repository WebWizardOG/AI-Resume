# resume_matcher.py - Complete HR Tech project
import spacy
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier
import re
import json
from pathlib import Path

class ResumeMatcher:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
        self.matcher_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.job_descriptions = {}
        self resumes = {}
        
    def extract_resume_data(self, resume_text):
        """Extract skills, experience, education using NLP"""
        doc = self.nlp(resume_text)
        
        skills = []
        experience_years = 0
        education = []
        
        # Extract skills (nouns + proper nouns)
        for ent in doc.ents:
            if ent.label_ in ['ORG', 'PRODUCT', 'SKILL']:
                skills.append(ent.text.lower())
        
        # Experience extraction
        exp_patterns = re.findall(r'(\d+)\s*(?:years?|yrs?|year)', resume_text, re.IGNORECASE)
        experience_years = sum(int(x) for x in exp_patterns) if exp_patterns else 0
        
        # Education
        edu_keywords = ['bachelor', 'master', 'phd', 'bs', 'ms', 'msc']
        for sent in doc.sents:
            if any(keyword in sent.text.lower() for keyword in edu_keywords):
                education.append(sent.text.strip())
        
        return {
            'skills': list(set(skills)),
            'experience_years': experience_years,
            'education': education[:2],  # Top 2
            'full_text': resume_text.lower()
        }
    
    def load_sample_data(self):
        """Load sample resumes and job descriptions"""
        sample_resumes = {
            'resume1': """John Doe, Software Engineer with 5 years experience in Python, Django, AWS. 
                       B.Tech from IIT Delhi. Built scalable web applications serving 1M+ users.""",
            'resume2': """Priya Sharma, Data Scientist, 3 years Python, Machine Learning, TensorFlow. 
                       Masters from Stanford. Published 2 papers on NLP.""",
            'resume3': """Rahul Kumar, Full Stack Developer, React, Node.js, MongoDB, 4 years experience."""
        }
        
        sample_jobs = {
            'job1': "Python Backend Developer - Django, FastAPI, PostgreSQL, AWS, 3+ years",
            'job2': "Data Scientist - Python, ML, TensorFlow, NLP experience required",
            'job3': "Full Stack Developer - React, Node.js, MongoDB"
        }
        
        self.resumes = {k: self.extract_resume_data(v) for k, v in sample_resumes.items()}
        self.job_descriptions = sample_jobs
        print("Sample data loaded [web:2]")
    
    def train_job_matcher(self):
        """Train model to match resumes to jobs"""
        # Create training data
        resume_texts = [' '.join(r['skills']) + ' ' + r['full_text'] for r in self.resumes.values()]
        job_texts = list(self.job_descriptions.values())
        
        # TF-IDF features
        all_texts = resume_texts + job_texts
        tfidf_matrix = self.tfidf.fit_transform(all_texts)
        
        # Create similarity scores as features
        similarities = []
        for resume_text in resume_texts:
            resume_vec = self.tfidf.transform([resume_text])
            job_sims = [cosine_similarity(resume_vec, self.tfidf.transform([job]))[0][0] 
                       for job in job_texts]
            similarities.append(job_sims)
        
        # Train classifier (simplified - real would use labeled data)
        X = np.array(similarities)
        y = np.array([0, 1, 2])  # Job indices
        self.matcher_model.fit(X, y)
        
        self.tfidf_matrix = tfidf_matrix
        print("Job matching model trained [web:2]")
    
    def match_resumes_to_jobs(self):
        """Find best resume-job matches"""
        results = []
        for resume_name, resume_data in self.resumes.items():
            best_match_score = 0
            best_job = None
            
            resume_text = ' '.join(resume_data['skills']) + ' ' + resume_data['full_text']
            resume_vec = self.tfidf.transform([resume_text])
            
            for job_name, job_desc in self.job_descriptions.items():
                job_vec = self.tfidf.transform([job_desc])
                score = cosine_similarity(resume_vec, job_vec)[0][0]
                
                if score > best_match_score:
                    best_match_score = score
                    best_job = job_name
                    
            results.append({
                'resume': resume_name,
                'best_job': best_job,
                'match_score': best_match_score * 100,
                'skills': resume_data['skills'][:5]
            })
        
        return sorted(results, key=lambda x: x['match_score'], reverse=True)
    
    def generate_report(self, matches):
        """Generate matching report"""
        df = pd.DataFrame(matches)
        print("\n🏆 BEST RESUME-JOB MATCHES:")
        print(df.to_string(index=False))
        
        # Save detailed report
        df.to_csv('resume_matches.csv', index=False)
        with open('match_report.json', 'w') as f:
            json.dump(matches, f, indent=2)
        print("Detailed reports saved [web:2]")
    
    def run_full_pipeline(self):
        """Execute complete HR matching pipeline"""
        print("🤖 Starting AI Resume Matcher...")
        self.load_sample_data()
        self.train_job_matcher()
        matches = self.match_resumes_to_jobs()
        self.generate_report(matches)
        print("✅ Resume matching complete!")

# RUN PROJECT
if __name__ == "__main__":
    matcher = ResumeMatcher()
    matcher.run_full_pipeline()
