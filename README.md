# CryoScreen AI — AI-Based Resume Screening System

**Capstone Project:** Emerging Tools and Applications  
**Student:** D. Sanjay Bhargav | **PRN:** 250200509 | **Section:** Section-7  

## Overview
**CryoScreen AI** is an explainable, bias-aware **AI-Based Resume Screening System** that analyzes uploaded resumes and ranks candidates against target Job Descriptions (JDs) using a hybrid NLP and Machine Learning pipeline:

1. **TF-IDF + L2 Cosine Similarity** — Sparse lexical weighting for exact keyword precision and transparent term-level attribution.
2. **NLP Skill & Entity Extraction** — Structured skill taxonomy matching, experience/education extraction, and optional **Blind Screening Mode (PII Redaction)** to reduce demographic bias.
3. **Sentence Transformers (SBERT / `all-MiniLM-L6-v2`)** — Dense semantic vector similarity to capture domain synonyms and contextual equivalence even when exact keywords differ.

The project ships in **two complete, light-cold glassmorphic interfaces**:
- **`index.html`** — Zero-install, self-contained interactive web application (runs directly in any modern browser).
- **`streamlit_app.py`** — Full Python **Streamlit** ML inference app powered by `scikit-learn`, `sentence-transformers`, and `pypdf`.

---

## Project Structure
```text
CryoScreen_AI_Capstone_Project_250200509/
├── index.html                        # Standalone glassmorphic interactive web app
├── streamlit_app.py                  # Python Streamlit ML inference app
├── requirements.txt                  # Python dependencies for Streamlit deployment
├── PROJECT_PROPOSAL.md               # 1-page proposal ready for Google Classroom submission
├── DEMO_GUIDE.md                     # Step-by-step professor viva & demo script
├── README.md                         # Project documentation & verified references
├── sample_job_descriptions/          # 3 sample JDs (ML/NLP, Full-Stack, Data/BI)
└── test_resumes/                     # 6 tailored test-case resumes for evaluation
```

---

## Quick Start

### Option A — Instant Browser Launch (Zero Setup)
1. Double-click **`index.html`** (or open it in Chrome, Edge, or Firefox).
2. Drag and drop the 6 `.txt` files from **`test_resumes/`** into the **Resume Intake** dropzone.
3. Adjust the **Hybrid Scoring Weights**, toggle **Blind Screening Mode**, and inspect the **Model Analytics** and **ML Architecture** tabs.

### Option B — Python Streamlit ML Inference App
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Upload `.txt` or `.pdf` resumes from `test_resumes/`, paste a JD from `sample_job_descriptions/`, and inspect real-time TF-IDF + `all-MiniLM-L6-v2` rankings.

---

## Mathematical Formulation
- **Smoothed TF-IDF:** $\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$, with L2 vector normalization so cosine similarity equals the dot product.
- **Hybrid Ranking Score:**
  $$\text{Score} = \alpha \cdot \text{Cos}_{\text{TF-IDF}} + \beta \cdot \text{Cos}_{\text{Semantic}} + \gamma \cdot \text{SkillCoverage}, \quad (\alpha + \beta + \gamma = 1)$$
- **Ranking Evaluation:** Normalized Discounted Cumulative Gain ($\text{NDCG@K} = \text{DCG@K} / \text{IDCG@K}$), Precision@K, Recall@K, and F1-Score.

---

## Verified References
1. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
2. Hugging Face / Sentence-Transformers. *all-MiniLM-L6-v2 (384-dimensional dense vector model)*. [Hugging Face Model Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
3. UKP Lab & Hugging Face. *SentenceTransformers Documentation & Two-Step Retrieval*. [sbert.net](https://sbert.net/docs/sentence_transformer/usage/usage.html)
4. scikit-learn Developers. *TfidfVectorizer API Reference*. [scikit-learn Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
5. Explosion AI / spaCy. *Linguistic Features & Named Entity Recognition (NER)*. [spaCy Documentation](https://spacy.io/usage/linguistic-features)
6. scikit-learn Developers & Evidently AI. *Normalized Discounted Cumulative Gain (NDCG)*. [sklearn.metrics.ndcg_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) | [Evidently AI NDCG Guide](https://www.evidentlyai.com/ranking-metrics/ndcg-metric)
7. IJFMR (2025). *Automatic Resume Screening Using SBERT & Bias Mitigation*. [IJFMR Paper](https://www.ijfmr.com/papers/2025/5/57538.pdf)
8. ResearchGate (2026). *An NLP-Based Automated System for Resume Screening, Job Matching, and Candidate Ranking Using TF-IDF and Cosine Similarity*. [ResearchGate Publication](https://www.researchgate.net/publication/416897092_AN_NLP-BASED_AUTOMATED_SYSTEM_FOR_RESUME_SCREENING_JOB_MATCHING_AND_CANDIDATE_RANKING_USING_TF-IDF_AND_COSINE_SIMILARITY)
