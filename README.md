# Newsgroups Information Retrieval

**Building and comparing three search models, then discovering topics, on the 20 Newsgroups corpus.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NLTK](https://img.shields.io/badge/NLTK-154F5B) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

![Term frequencies, category balance, model comparison and topic mix](docs/overview.png)

## Corpus

1,774 posts from three newsgroups, with headers, footers and quoted text removed so models cannot cheat:

| Category | Share |
|---|---|
| `sci.space` | about a third |
| `comp.graphics` | about a third |
| `rec.sport.baseball` | about a third |

## Pipeline

```mermaid
flowchart TB
    A[Raw posts] --> B[Lowercase, strip noise]
    B --> C[Tokenise]
    C --> D[Remove stop words]
    D --> E[Stem and lemmatise]
    E --> F[TF-IDF and<br/>Bag-of-Words]
    F --> G[Vector space]
    F --> H[Boolean]
    F --> I[BM25]
    F --> J[LDA topics]
```

Both matrices are 1,774 × 1,000 (`max_features=1000`, `min_df=2`, `max_df=0.8`).

## Retrieval models

| Model | How it ranks | Strength | Weakness |
|---|---|---|---|
| **Vector space** | Cosine similarity of TF-IDF vectors | Good all-round ranking | Ignores word order |
| **Boolean** | Number of query terms matched | Simple and predictable | Coarse, ties everywhere |
| **BM25** | Term frequency with saturation and length normalisation | Strong on specific terms | Parameters to tune |

## Evaluation

Queries: *space shuttle mission*, *computer graphics rendering*, *baseball game scores*. A result counts as relevant if it comes from the matching newsgroup.

| Model | Mean precision at 5 |
|---|---|
| Vector space | 1.00 |
| Boolean | about 0.93 |
| BM25 | 1.00 |

Recall is under 1% by construction: five results out of roughly 590 relevant documents. Precision at 5 is the meaningful figure, and category labels are a lenient stand-in for true relevance.

## Topics found by LDA

| Topic | Top terms | Theme |
|---|---|---|
| 1 | year, would, think, game, team, time | Sport and discussion |
| 2 | space, nasa, data, graphic, system | Space and computing |
| 3 | image, file, program, launch, jpeg, orbit | Images and missions |

The topics overlap, as expected with only three and a small vocabulary.

## Run it

```bash
git clone https://github.com/mohamedojaheen/newsgroups-information-retrieval.git
cd newsgroups-information-retrieval
pip install -r requirements.txt
python retrieval.py
```

The corpus and NLTK resources download on first run.

## Files

| File | Contents |
|---|---|
| `retrieval.py` | The whole pipeline as a script |
| `retrieval.ipynb` | The same with commentary and saved outputs |
| `docs/overview.png` | Summary figures |

## Next steps

Graded relevance judgements, a larger query set, nDCG and mean average precision across many queries, and an embedding-based retriever for comparison.
