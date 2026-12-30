# Intelligent LLM Routing Using Cross-Attention for Quality and Cost Optimization

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Research](https://img.shields.io/badge/Project-Applied%20AI%20Research-blue)

## Overview

Large Language Models (LLMs) differ significantly in their reasoning capabilities, response quality, computational requirements, and inference costs. Using a single LLM for every query can lead to unnecessary expenditure or suboptimal response quality.

This project develops an intelligent, query-aware LLM routing framework that dynamically selects suitable language models based on semantic query characteristics, historical model capabilities, predicted response quality, and estimated inference cost.

The proposed architecture integrates Sentence-BERT embeddings, domain and task classification, K-Means clustering, multi-head cross-attention, quality–cost prediction, uncertainty estimation, and an interactive Streamlit application with user feedback.

## Project Highlights

| Metric | Value |
|---|---:|
| Query–model interaction records | 548,059 |
| Benchmark datasets | 27 |
| Historical LLM identifiers | 40 |
| Source JSON files | 700 |
| Cost-supported LLMs | 31 |
| Semantic query clusters | 16 |
| Enriched query features | 795 |
| Cross-attention heads | 4 |
| Held-out comparative evaluation queries | 3,755 |
| Answer correctness on binary benchmark subset | 72.70% |

## Research Objectives

- Develop query-aware LLM model selection using semantic representations.
- Learn relationships between user queries and historical LLM capabilities through multi-head cross-attention.
- Optimize the trade-off between response quality and inference cost.
- Compare shared neural prediction architectures against independently trained predictors.
- Investigate prediction uncertainty and the feasibility of latency-aware routing.
- Benchmark the proposed router against conventional and research-inspired routing strategies.
- Integrate user feedback and alternative-model regeneration into an interactive application.

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Text Normalization]
    B --> C[Sentence-BERT MPNet Embeddings]
    C --> D[Domain Classification]
    C --> E[Task Classification]
    C --> F[Semantic Embeddings]
    D --> G[795-Dimensional Query Features]
    E --> G
    F --> G
    F --> H[PCA and K-Means Clustering]
    H --> I[Historical LLM Capability Profiles]
    G --> J[Multi-Head Cross-Attention]
    I --> J
    J --> K[Quality Prediction]
    J --> L[Cost Prediction]
    K --> M[Quality-Cost Optimization]
    L --> M
    M --> N[Eligible LLM Ranking]
    N --> O[OpenRouter API]
    O --> P[Generated Response]
    P --> Q[User Feedback]
    Q --> R[SQLite Feedback Monitoring]
    Q --> S[Alternative-Model Retry]
    S --> O
```

## Dataset

The project uses benchmark data obtained from LLMRouterBench.

The benchmark files used in this implementation contained 548,059 query–model interaction records across 27 benchmark datasets and 40 historical LLM identifiers.

| Dataset characteristic | Value |
|---|---:|
| Benchmark datasets | 27 |
| Model identifiers | 40 |
| Source JSON files | 700 |
| Standardized records | 548,059 |
| Model–dataset combinations | 661 |
| Standardized fields per record | 16 |

The standardized dataset includes user queries, formatted prompts, model predictions, ground-truth responses, benchmark quality scores, token consumption, generation cost, and model metadata.

Data preparation includes schema standardization, missing-value analysis, duplicate-query inspection, score validation, and benchmark-level domain and task labeling.

## Methodology

### 1. Dataset Preparation and NLP Analysis

The benchmark dataset was cleaned and standardized into a consistent format.

Exploratory NLP analysis included:

- Text normalization
- Tokenization
- Part-of-Speech tagging
- Named Entity Recognition
- N-gram analysis
- Query-length analysis
- Domain and task classification

Traditional linguistic features were explored for analysis rather than imposed as mandatory inputs to the final embedding pipeline.

### 2. Semantic Embeddings and Query Classification

The final routing architecture uses the pretrained Sentence-BERT model `all-mpnet-base-v2` to generate 768-dimensional semantic query embeddings.

The semantic representation is combined with predicted domain and task probability distributions:

| Feature | Dimensions |
|---|---:|
| Sentence-BERT embeddings | 768 |
| Domain probabilities | 9 |
| Task-type probabilities | 18 |
| **Total query features** | **795** |

The pretrained embedding model remains frozen, while downstream classifiers and routing models learn task-specific patterns.

### 3. K-Means Clustering and Model Capability Profiles

Principal Component Analysis reduces the semantic embeddings from 768 to 32 dimensions before MiniBatch K-Means clustering.

Three cluster configurations were evaluated.

| Number of clusters | Silhouette score |
|---|---:|
| 8 | 0.1732 |
| **16** | **0.2087** |
| 24 | 0.2037 |

The 16-cluster configuration was selected based on the highest observed silhouette score.

Historical model capability profiles were constructed using cluster centroids, mean quality scores, observation indicators, and normalized observation counts.

The resulting capability tensor has dimensions:

**40 LLMs × 16 clusters × 35 features**

### 4. Multi-Head Cross-Attention Router

The proposed router uses model-conditioned multi-head cross-attention to identify relevant historical performance patterns for each query–model combination.

Architecture characteristics:

- 795-dimensional enriched query representation
- Learnable candidate-model embeddings
- 64-dimensional hidden representation
- Four attention heads
- Residual connections and layer normalization
- Feed-forward quality prediction network
- Sigmoid output for predicted quality between 0 and 1

The model-conditioned query representation acts as the attention query, while historical cluster-level capability profiles provide the attention keys and values.

### 5. Quality and Cost Prediction

Two prediction architectures were investigated.

**Method 1 — Shared Cross-Attention Network**

A shared neural backbone with separate quality and cost prediction heads.

**Method 2 — Independent Predictors**

The original cross-attention quality predictor combined with a separate semantic Gradient Boosting cost predictor.

Both approaches were evaluated on 3,756 held-out queries.

| Metric | Shared Network | Separate Predictors |
|---|---:|---:|
| Quality MSE | 0.186432 | 0.187583 |
| Cost MAE | 0.004500 | 0.004205 |
| Routing Utility | 0.546122 | 0.544201 |

The shared network achieved slightly better quality prediction, while the separate predictor achieved lower cost prediction error.

The difference in routing utility was small and statistically inconclusive.

### 6. Uncertainty Estimation and Latency Analysis

Two uncertainty estimation approaches were evaluated:

- Monte Carlo Dropout using 30 stochastic forward passes.
- Historical model–cluster performance variability.

Spearman correlation between estimated uncertainty and prediction error:

| Prediction | MC Dropout | Historical Variability |
|---|---:|---:|
| Quality | 0.4832 | 0.2964 |
| Cost | 0.0713 | 0.3569 |

MC Dropout was more informative for quality uncertainty, while historical variability performed better for cost uncertainty.

An exploratory uncertainty-aware routing experiment increased mean realized utility from 0.5107 to 0.5205 on 256 validation queries.

Latency metadata was also examined across 700 benchmark files. However, the absence of reliable request-level timing measurements prevented the development of a validated per-query latency predictor.

### 7. Streamlit Application and OpenRouter Integration

The application prototype integrates the trained routing components with external language models through OpenRouter.

Features include:

- Query-aware LLM selection
- Configurable quality–cost preferences
- Predicted response quality
- Estimated inference cost
- Domain and task predictions
- Uncertainty information
- Text and document input
- Compatible vision-model pathway
- Alternative-model regeneration

The implementation established 13 candidate OpenRouter model mappings from the historical benchmark model collection.

Model availability depends on the API catalog and account accessibility.

Offline routing functionality and mocked API request handling were verified. Live end-to-end inference requires further validation using an active OpenRouter API key.

### 8. User Feedback and Monitoring

The application includes a persistent SQLite-based feedback mechanism.

Users can mark responses as Helpful or Not Helpful and request regeneration using the next eligible model.

The system supports:

- Independent feedback for each generated response
- Response-linked retry tracking
- Model-specific feedback statistics
- One additional regeneration attempt
- Descriptive feedback monitoring dashboard

The current feedback mechanism supports monitoring rather than automatic online retraining.

## Experimental Results

The final comparative evaluation was conducted on 3,755 held-out queries using 31 cost-supported LLM candidates.

The quality–cost preference parameter was set to λ = 0.25.

### Routing Performance

| Routing Method | Quality ↑ | Cost ↓ | Utility ↑ | Oracle Gap ↓ |
|---|---:|---:|---:|---:|
| Oracle | 0.69947 | 0.00181 | 0.68754 | 0.00000 |
| Embedding KNN (Adapted) | 0.56789 | 0.00193 | 0.55517 | 0.13237 |
| **Cross-Attention Router** | **0.54885** | **0.00358** | **0.52524** | **0.16230** |
| Pairwise Preference (Adapted) | 0.52836 | 0.00073 | 0.52354 | 0.16399 |
| Best Single Model | 0.55394 | 0.00725 | 0.50616 | 0.18138 |
| Random Router | 0.48154 | 0.00662 | 0.43795 | 0.24959 |
| Cheapest Model | 0.43640 | 0.00074 | 0.43153 | 0.25601 |

The proposed cross-attention router achieved higher routing utility than the Best Single, Random, and Cheapest baselines.

Compared with the Best Single Model, the cross-attention router achieved approximately 50.6% lower mean recorded inference cost while retaining approximately 99.1% of its mean response quality.

However, the adapted Embedding KNN router achieved the highest utility among the non-Oracle methods.

The research-inspired comparison methods are locally implemented adaptations rather than direct executions of official published routing implementations.

### Answer Correctness

An additional evaluation was conducted on 857 held-out questions from nine benchmarks with binary success indicators.

| Routing Method | Answer Correctness |
|---|---:|
| Oracle | 87.16% |
| Embedding KNN (Adapted) | 79.58% |
| Best Single Model | 79.00% |
| **Cross-Attention Router** | **72.70%** |
| Pairwise Preference (Adapted) | 67.21% |
| Random Router | 57.76% |
| Cheapest Model | 44.46% |

### Model-Selection Classification

The selected LLMs were compared against Oracle model assignments.

| Metric | Cross-Attention Router |
|---|---:|
| Model-selection accuracy | 43.12% |
| Macro-precision | 28.28% |
| Macro-recall | 31.36% |
| Macro-F1 score | 24.62% |

Model-selection accuracy and answer correctness measure different objectives. Selecting a different LLM from the Oracle can still produce a correct answer.

## Key Research Findings

- Intelligent routing can provide a better quality–cost trade-off than fixed-model or random selection.
- Cross-attention provides a mechanism for learning query-specific relationships with historical LLM capabilities.
- Shared and independent quality–cost prediction architectures exhibit different performance advantages.
- Uncertainty estimation methods vary in effectiveness depending on the prediction objective.
- Simpler embedding-based routing remains a competitive baseline.
- Greater architectural complexity does not necessarily guarantee superior routing performance.

## Experimental Reliability

The project incorporates several measures to improve experimental reliability:

- Grouped query-level training, validation, and test splits.
- Identical normalized queries assigned to the same split.
- Training-only PCA and K-Means fitting.
- Five-fold out-of-fold model capability profiles for training.
- Training-only historical profiles for validation and test evaluation.
- Common held-out queries for comparative router evaluation.
- Explicit reporting of limitations and inconclusive experimental outcomes.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| NLP | Sentence-Transformers, Hugging Face Transformers, NLTK, spaCy |
| Machine Learning | Scikit-learn |
| Semantic Representation | Sentence-BERT, MPNet |
| Clustering | PCA, MiniBatch K-Means |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy |
| Visualization | Matplotlib |
| Application | Streamlit |
| LLM API | OpenRouter |
| Feedback Storage | SQLite |
| Development | Jupyter Notebook |

## Repository Structure

```text
intelligent-llm-routing/
├── README.md
├── 01_Dataset_Preparation.ipynb
├── 02_03_Query_Analysis.ipynb
├── 04_Cross_Attention_Router.ipynb
├── 05_Quality_Cost_Prediction.ipynb
├── 06_Uncertainty_Latency.ipynb
├── 07_08_Router_Feedback.ipynb
├── 09_Router_Comparison.ipynb
├── Research_Report.pdf
└── Project_Presentation.pdf
```

## Getting Started

### Clone the repository

```bash
git clone https://github.com/KshitiAnilKumar/intelligent-llm-routing.git
cd intelligent-llm-routing
```

### Install core dependencies

```bash
pip install torch transformers sentence-transformers
pip install scikit-learn pandas numpy scipy matplotlib
pip install nltk spacy joblib tqdm
pip install streamlit requests pypdf python-docx openpyxl
pip install jupyter
```

### Explore the notebooks

```bash
jupyter notebook
```

Execute the notebooks in their numbered order.

The notebooks were developed across multiple experimental stages, with later stages depending on saved datasets, model checkpoints, embeddings, and intermediate artifacts.

Large benchmark datasets and generated model artifacts are not bundled with this repository. To reproduce the complete pipeline, obtain the original benchmark data, configure the local paths in each notebook, and regenerate the required intermediate artifacts.

The Streamlit application files are generated through the Step 7 and Step 8 notebook. Live response generation requires the appropriate trained artifacts and a valid OpenRouter API key.

Never commit API keys or other credentials to the repository.

## Limitations and Future Work

- Expand model coverage beyond the currently cost-supported candidates.
- Collect request-level latency measurements for quality–cost–latency optimization.
- Improve model capability representations and cross-attention architectures.
- Further validate uncertainty-aware routing on larger evaluation sets.
- Incorporate verified user feedback into periodic model retraining.
- Compare against official published routing implementations.
- Conduct live end-to-end deployment experiments.
- Evaluate routing reliability across more diverse and unseen workloads.

## Project Documentation

- [Research Report](Research_Report.pdf)
- [Project Presentation](Project_Presentation.pdf)

## Research References

1. Pulishetty et al. — One Head, Many Models: Cross-Attention Routing for Cost-Aware LLM Selection. [Paper](https://arxiv.org/abs/2509.09782)
2. Song et al. — IRT-Router: Effective and Interpretable Multi-LLM Routing via Item Response Theory.
3. Li et al. — LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing. [Paper](https://arxiv.org/abs/2601.07206)
4. Hu et al. — RouterBench: A Benchmark for Multi-LLM Routing System. [Paper](https://arxiv.org/abs/2403.12031)
5. Chen, Zaharia and Zou — FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.
6. Reimers and Gurevych — Sentence-BERT: Sentence Embeddings Using Siamese BERT-Networks.
7. Ong et al. — RouteLLM: Learning to Route LLMs from Preference Data.

This repository documents an academic applied AI research project investigating efficient, reliable, and cost-aware Large Language Model selection.
