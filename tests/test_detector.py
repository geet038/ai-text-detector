"""Tests for AI Text Detector"""
import pytest
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, '.')

from src.models.detector import AITextDetector


class TestAITextDetector:
    """Tests for AITextDetector class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.detector = AITextDetector()
        
        # Create sample training data
        np.random.seed(42)
        n_samples = 100
        
        self.X_train = pd.DataFrame({
            'perplexity_score': np.random.uniform(10, 100, n_samples),
            'burstiness_index': np.random.uniform(0, 1, n_samples),
            'syntactic_variability': np.random.uniform(0, 1, n_samples),
            'semantic_coherence_score': np.random.uniform(0, 1, n_samples),
            'lexical_diversity_ratio': np.random.uniform(0, 1, n_samples),
            'readability_grade_level': np.random.uniform(5, 15, n_samples),
            'generation_confidence_score': np.random.uniform(0, 1, n_samples),
            'prompt_complexity_score': np.random.uniform(0, 1, n_samples)
        })
        self.y_train = np.random.randint(0, 2, n_samples)
    
    def test_train(self):
        """Test model training."""
        self.detector.train(self.X_train, self.y_train)
        assert self.detector.model is not None
    
    def test_predict(self):
        """Test predictions."""
        self.detector.train(self.X_train, self.y_train)
        predictions = self.detector.predict(self.X_train)
        assert len(predictions) == len(self.y_train)
        assert all(p in [0, 1] for p in predictions)
    
    def test_predict_proba(self):
        """Test probability predictions."""
        self.detector.train(self.X_train, self.y_train)
        proba = self.detector.predict_proba(self.X_train)
        assert proba.shape == (len(self.y_train), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
    
    def test_detect(self):
        """Test detect function."""
        self.detector.train(self.X_train, self.y_train)
        
        sample = {
            'perplexity_score': 50.0,
            'burstiness_index': 0.5,
            'syntactic_variability': 0.5,
            'semantic_coherence_score': 0.5,
            'lexical_diversity_ratio': 0.5,
            'readability_grade_level': 10.0,
            'generation_confidence_score': 0.5,
            'prompt_complexity_score': 0.5
        }
        
        result = self.detector.detect(sample)
        assert 'prediction' in result
        assert result['prediction'] in ['AI', 'Human']
        assert 'ai_probability' in result
        assert 'confidence' in result
    
    def test_feature_importance(self):
        """Test feature importance retrieval."""
        self.detector.train(self.X_train, self.y_train)
        importance = self.detector.get_feature_importance()
        assert len(importance) == 8
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
