# NINU AI (نينو) | مساعد اللائحة الأكاديمية

Arabic RAG assistant that answers students' questions about the 2024 bylaw of the
Faculty of Engineering, New Ismailia National University (credit-hours system).

## The problem

Students need quick answers about registration limits, attendance, graduation requirements and
course prerequisites, but the answers are buried in a long bylaw PDF and its tables.

## The solution

NINU solves this: the student asks in Arabic (including Egyptian dialect) and gets an answer
grounded in the bylaw and curriculum data. When the bylaw has no answer, it is designed to say so.
Answers are guidance only; the academic advisor has the final word.

## Screenshots

These show the NINU web interface. The code in this repository ships the Streamlit interface (`app.py`).

| Home | Greeting |
|---|---|
| ![Home](docs/screenshots/home.jpg) | ![Greeting](docs/screenshots/greeting.jpg) |

| Prerequisite impact | Registration load by GPA |
|---|---|
| ![Prerequisites](docs/screenshots/prerequisites.jpg) | ![Registration](docs/screenshots/registration-load.jpg) |

## How it works

PDF extraction and Arabic text repair → chunking (721 chunks) → Arabic preprocessing →
retrieval → answer generation with an LLM.

## Evaluation

On 40 answerable and 5 out-of-scope questions:

| Metric | Value |
|---|---|
| Hit@5, hybrid retriever | 0.95 |
| MRR, hybrid retriever | 0.77 |
| Key-fact recall of answers | 0.725 |
| Correct abstention on out-of-scope questions | 5/5 |

Full comparisons of preprocessing steps, extraction repair and retrievers are in [`results/`](results).

## Run

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key      # Windows PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
```

Other providers are supported, see `src/llm.py`. Never commit API keys.

## Structure

```
├── app.py              Streamlit interface
├── src/                extraction, preprocessing, retrieval, planning, answering, evaluation
├── data/               bylaw, chunks, curriculum, evaluation questions
├── results/            experiment outputs
├── assets/             logos
├── docs/screenshots/
└── run_experiments.py
```
