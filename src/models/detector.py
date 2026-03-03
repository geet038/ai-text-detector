"""
AI Text Detector

Detect whether text is AI-generated or human-written based on linguistic features.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier


class AITextDetector:
    """
    A classifier to detect AI-generated text based on linguistic features.
    
    Features used:
    - perplexity_score: Language model perplexity
    - burstiness_index: Variation in sentence patterns
    - syntactic_variability: Diversity in sentence structure
    - semantic_coherence_score: Logical flow of ideas
    - lexical_diversity_ratio: Vocabulary richness
    - readability_grade_level: Text complexity level
    - generation_confidence_score: Model confidence
    - prompt_complexity_score: Complexity of input prompt
    """
    
    DEFAULT_FEATURES = [
        'perplexity_score', 'burstiness_index', 'syntactic_variability',
        'semantic_coherence_score', 'lexical_diversity_ratio',
        'readability_grade_level', 'generation_confidence_score',
        'prompt_complexity_score'
    ]
    
    def __init__(self):
        """Initialize the detector."""
        self.model = None
        self.scaler = None
        self.features = self.DEFAULT_FEATURES
    
    def load_model(self, filepath):
        """
        Load a trained model from file.
        
        Args:
            filepath: Path to the joblib model file
        """
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data.get('scaler', None)
        self.features = data.get('features', self.DEFAULT_FEATURES)
        print(f"Model loaded from {filepath}")
    
    def save_model(self, filepath):
        """
        Save the model to file.
        
        Args:
            filepath: Path to save the model
        """
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'features': self.features
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def train(self, X, y, **kwargs):
        """
        Train the detector.
        
        Args:
            X: Feature DataFrame or array
            y: Target labels (0=Human, 1=AI)
            **kwargs: Additional arguments for RandomForestClassifier
        """
        self.model = RandomForestClassifier(
            n_estimators=kwargs.get('n_estimators', 100),
            max_depth=kwargs.get('max_depth', None),
            random_state=kwargs.get('random_state', 42)
        )
        self.model.fit(X, y)
        print("Model trained successfully")
    
    def predict(self, X):
        """
        Predict whether text is AI-generated.
        
        Args:
            X: Feature DataFrame or array
            
        Returns:
            Array of predictions (0=Human, 1=AI)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X[self.features].values
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Feature DataFrame or array
            
        Returns:
            Array of probabilities [P(Human), P(AI)]
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X[self.features].values
        
        return self.model.predict_proba(X)
    
    def detect(self, features_dict):
        """
        Detect if text is AI-generated from feature dictionary.
        
        Args:
            features_dict: Dictionary with feature values
            
        Returns:
            Dictionary with prediction and confidence
        """
        features_df = pd.DataFrame([features_dict])
        
        prediction = self.predict(features_df)[0]
        probability = self.predict_proba(features_df)[0]
        
        return {
            'prediction': 'AI' if prediction == 1 else 'Human',
            'ai_probability': float(probability[1]),
            'human_probability': float(probability[0]),
            'confidence': float(max(probability))
        }
    
    def get_feature_importance(self):
        """
        Get feature importance from the trained model.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("Model doesn't have feature_importances_")
        
        return pd.DataFrame({
            'feature': self.features,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


if __name__ == "__main__":
    # Example usage
    detector = AITextDetector()
    
    # Sample features (normally extracted from text)
    sample = {
        'perplexity_score': 45.0,
        'burstiness_index': 0.3,
        'syntactic_variability': 0.6,
        'semantic_coherence_score': 0.5,
        'lexical_diversity_ratio': 0.4,
        'readability_grade_level': 10.0,
        'generation_confidence_score': 0.7,
        'prompt_complexity_score': 0.5
    }
    
    print("AI Text Detector initialized.")
    print("Load a trained model with detector.load_model('path/to/model.joblib')")
