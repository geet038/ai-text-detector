# AI vs Human Text Detection

A machine learning project to classify text as AI-generated or human-written using linguistic features like perplexity, burstiness, and syntactic patterns.

## Dataset

The dataset contains 1,000 text samples with the following features:

| Feature | Description |
|---------|-------------|
| `content_text` | The text content |
| `author_type` | Target: AI or Human |
| `model_source` | Source model (GPT-4, Claude, Gemini, Human) |
| `perplexity_score` | Language model perplexity |
| `burstiness_index` | Variation in sentence patterns |
| `syntactic_variability` | Diversity in sentence structure |
| `semantic_coherence_score` | Logical flow of ideas |
| `lexical_diversity_ratio` | Vocabulary richness |
| `readability_grade_level` | Text complexity level |
| `generation_confidence_score` | Model confidence |

## Project Structure

```
AI Generated vs Human Written Text Dataset/
├── data/
│   └── AuthentiText_X_2026_AI_vs_Human_Detection_1K.csv
├── models/                 # Saved models
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── features/          # Feature engineering
│   ├── models/            # Model classes
│   └── utils/             # Utilities
├── reports/figures/       # Visualizations
└── tests/                 # Unit tests
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run notebooks in order:
1. Data exploration and visualization
2. Feature analysis and selection
3. Model training (Logistic Regression, Random Forest, XGBoost)
4. Model evaluation and comparison

## Key Findings

- AI-generated text typically shows lower burstiness
- Human text has higher lexical diversity
- Perplexity scores differ significantly between AI and human text

## License

MIT License
