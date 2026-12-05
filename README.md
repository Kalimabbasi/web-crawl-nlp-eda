# Large-Scale Web Crawl NLP & Exploratory Data Analysis

**Author:** Muhammad Kalim Khan Abbasi (`26i-8013`)  
**Dataset:** 50,000 Web Crawl Records (`20` columns)  
**Environment:** Python 3.13 (Google Colab) — `pandas`, `numpy`, `nltk`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`

---

## Overview

This repository contains the complete NLP preprocessing, normalization, feature-representation, and exploratory visualization pipeline for a **50,000-page web crawl corpus** (`data/Muhammad Kalim - dataset.csv` and `data/Muhammad Kalim - stopwords.txt`), along with the full technical report ([`report/Assignment3_Report.docx`](report/Assignment3_Report.docx)).

### Tasks Implemented in [`ASSIGNMENT3.ipynb`](ASSIGNMENT3.ipynb)

1. **Preprocessing & Tokenization (`Task 1`)**
   - Inspected the first 100 rows for schema, numeric distributions, and metadata anomalies:
     - `content_length == len(content)` held for **100/100** rows.
     - **24/100** rows carried non-English `language` tags (`de`: 8, `es`: 4, `pt`: 4, `fr`: 3, `nl`: 3, `it`: 2) despite English body text.
     - **10/100** rows returned non-200 HTTP statuses (`301`, `404`, `500`) while still holding full content and positive `page_rank`.
     - **14/100** non-HTML `mime_type` rows had `has_js=True` (**7/100** had raw HTML tags), and **38/100** rows contained unstripped HTML tags (`<div class='content'>`, `<a href=...>`).
   - Built a **165-word tailored stopword dictionary**: **148** base tokens from `stopwords.txt` + **17** dataset-specific boilerplate/URL tokens (`anchors`, `archive`, `blogsite`, `co`, `content`, `datasource`, `de`, `demo`, `edu`, `example`, `gov`, `mediacenter`, `newsportal`, `openweb`, `sample`, `techhub`, `uk`).
   - Replaced ASCII punctuation with spaces (preventing HTML/URL delimiters from gluing adjacent tokens), lowercased, split on whitespace, removed stopwords, and printed 10-page examples.
2. **Stemming & Lemmatization (`Task 2`)**
   - Compared **Snowball Stemming** (`0.72 s` for 50,000 docs; vocabulary `65 -> 64`) against **POS-tagged WordNet Lemmatization** (`353.14 s` — ~490x slower; vocabulary `65 -> 67`) across 10 sample documents.
   - Selected **WordNet Lemmatization** for downstream representations because Snowball produced truncated non-words (`analysi`, `descript`, `imag`, `mapreduc`, `servic`, `titl`), whereas lemmatization preserved valid dictionary words.
3. **Bag-of-Words Document-Term Matrix (`Task 3`)**
   - Built a pruned BoW DTM (`min_df=5`, `max_df=0.85`): **50,000 documents × 67 terms**, **2,518,933 / 3,350,000** non-zero entries (**24.81% sparsity / 75.19% density**, `19.41 MB` CSR sparse vs. `12.78 MB` dense `int32`), with **0** terms pruned.
   - Extracted the Top 50 terms by document frequency (led by `vector` in `38,832` docs / `77.66%`, `anchor` in `38,827`, `service` in `38,808`).
4. **TF-IDF Top-K Experiments (`Task 4`)**
   - Evaluated L2-normalized TF-IDF (`smooth_idf=True`) for `K = 50, 100, 200`:
     - `K = 50` captured **76.63%** of total aggregate TF-IDF mass (`313,293.0464`).
     - `K = 100` and `K = 200` captured **100.00%** (all **67** active unigrams).
   - Exported `K = 100` vectors in `.npy` (`12.78 MB`) and `.csv` (`30.10 MB`) formats. Top-ranked terms (`link`: `4,829.07`, `service`: `4,824.92`, `request`: `4,818.30`, `scala`: `4,816.95`, `javascript`: `4,815.73`) exhibited nearly uniform IDF values (`1.25–1.26`).
5. **Visualizations & Interpretations (`Task 5`)**
   - **PCA Projections (`K = 100`)**: PC1 (`1.64%`) and PC2 (`1.63%`) explain **3.27%** total variance with no separation by `language` or `http_status`.
   - **Hierarchical Cluster Map (`500` docs × Top `50` terms)**: uniform weight spread without distinct topic clusters.
   - **Top 30 Aggregate TF-IDF Bar Chart**: narrow band between `4,802` and `4,829`.
   - **Top 50 Term Correlation Heatmap**: all off-diagonal Pearson correlations lie within `[-0.03, +0.03]`, confirming near-independence of terms.

---

## Visualizations

| Top 25 BoW Terms by Document Frequency | PCA of TF-IDF (`K=100`) by Language & HTTP Status |
|---|---|
| ![Top 25 BoW Terms](figures/01_top25_bow_document_frequency.png) | ![PCA of TF-IDF](figures/02_pca_tfidf_k100.png) |

| Hierarchical Cluster Map (500 Docs × Top 50 Terms) | Top 30 Terms by Aggregate TF-IDF |
|---|---|
| ![Cluster Map](figures/03_clustermap_top50_k100.png) | ![Top 30 TF-IDF](figures/04_top30_aggregate_tfidf_k100.png) |

| Top 50 Term Correlation Heatmap |
|---|
| ![Term Correlation Heatmap](figures/05_correlation_heatmap_top50_k100.png) |

---

## Repository Structure

```text
web-crawl-nlp-eda/
├── ASSIGNMENT3.ipynb                     # Full annotated notebook with outputs & plots
├── data/
│   ├── Muhammad Kalim - dataset.csv      # 50,000-row web crawl dataset (50 MB)
│   └── Muhammad Kalim - stopwords.txt    # Base stopword list (148 words)
├── figures/
│   ├── 01_top25_bow_document_frequency.png
│   ├── 02_pca_tfidf_k100.png
│   ├── 03_clustermap_top50_k100.png
│   ├── 04_top30_aggregate_tfidf_k100.png
│   └── 05_correlation_heatmap_top50_k100.png
├── outputs/
│   ├── top50_bow_terms.csv               # Top 50 terms by document frequency
│   └── top25_tfidf_scores.csv            # Top 25 terms by aggregate TF-IDF score
├── report/
│   └── Assignment3_Report.docx           # Assignment report (Word)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/Kalimabbasi/web-crawl-nlp-eda.git
cd web-crawl-nlp-eda
pip install -r requirements.txt
jupyter notebook ASSIGNMENT3.ipynb
```

`ASSIGNMENT3.ipynb` automatically loads `data/Muhammad Kalim - dataset.csv` and `data/Muhammad Kalim - stopwords.txt` when run locally (and falls back to Google Colab upload only if those files are not present).
