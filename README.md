# Newsgroups Information Retrieval

**Three retrieval models and topic modelling compared on the 20 Newsgroups corpus.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-preprocessing-154F5B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LDA-F7931E?logo=scikitlearn&logoColor=white)

![Term frequencies, category balance, model comparison and topics](docs/overview.png)

## What it does

1. Loads 1,774 documents from `sci.space`, `rec.sport.baseball` and `comp.graphics`.
2. Cleans, tokenises, removes stop words, stems and lemmatises.
3. Builds Bag-of-Words and TF-IDF matrices.
4. Retrieves with a **Vector Space Model**, **Boolean retrieval** and **BM25**.
5. Evaluates with precision, recall and mean average precision.
6. Discovers three topics with **Latent Dirichlet Allocation**.

## Reading the results

Precision is high for all three models on the sample queries. Recall looks tiny only because each query returns a handful of documents out of hundreds of relevant ones. Relevance is judged by newsgroup category, a lenient proxy, and the query set is small.

## Run it

```bash
pip install -r requirements.txt
python retrieval.py
```

The dataset and NLTK resources download on first run. `retrieval.ipynb` holds the same work with commentary.
