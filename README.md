# Arabic Cybersecurity NLP

## Deep Learning — Lab 3

### Sequence Models and Transformer-Based Text Generation

**Student:** Kenza ABOUYAHIA  
**University:** Abdelmalek Essaadi University  
**Faculty:** Faculty of Sciences and Techniques of Tangier  
**Department:** Computer Science  
**Master:** Security IT & Big Data  
**Module:** Deep Learning  
**Professor:** Pr. ELAACHAK Lotfi  

---

## 1. Project Overview

For this lab, I wanted to apply what we learned about sequence models to a topic related to my field of study: cybersecurity. I worked with Arabic texts using PyTorch, recurrent neural networks and a Transformer model.

I divided my work into two parts:

- Arabic text relevance classification.
- Arabic text generation using AraGPT2.

## 2. Objectives

- Collect Arabic texts through web scraping.
- Construct a customized cybersecurity dataset.
- Assign relevance scores between 0 and 10.
- Implement Arabic NLP preprocessing techniques.
- Train RNN, Bidirectional RNN, GRU, and LSTM models.
- Optimize model hyperparameters.
- Evaluate classification performance.
- Fine-tune a pretrained Arabic GPT-2 model.
- Generate Arabic text from input prompts.

## 3. Dataset

I collected 1,825 Arabic texts from 35 source articles. I assigned relevance scores between 0 and 10 and converted them into five classes for the classification task.

### Class Distribution

| Label | Category | Samples |
|---|---|---:|
| 0 | Unrelated Topics | 373 |
| 1 | General Computing | 207 |
| 2 | Related Technology | 513 |
| 3 | Data Protection | 264 |
| 4 | Cybersecurity | 468 |
| | Total | 1825 |

I reviewed 50 samples more closely and corrected 15 labels.

I kept the original scores and labels so that the corrections could be traced.

### Dataset Splitting

| Split | Samples | Source Articles |
|---|---:|---:|
| Training | 1314 | 24 |
| Validation | 264 | 5 |
| Testing | 247 | 6 |

I split the dataset by source article rather than by individual text to reduce data leakage.

No exact text, sample ID, or source URL overlap
was detected between the three subsets.


### Data Sources and Redistribution

| Source | Articles | Text Samples | Percentage |
|---|---:|---:|---:|
| Arabic Wikipedia | 33 | 1708 | 93.59% |
| IBM | 1 | 73 | 4.00% |
| Kaspersky | 1 | 44 | 2.41% |
| Total | 35 | 1825 | 100% |

The complete source manifest is available in
[data/sources.csv](data/sources.csv).

Wikipedia content is generally distributed under
CC BY-SA licensing conditions.

Redistribution permissions for IBM and Kaspersky
content have not been verified.

Consequently, the complete collected dataset
and its original partitions are preserved locally
but excluded from public Git tracking.

The original experimental results remain unchanged.
Exact reproduction requires access to the original
dataset and its saved partitions.


## 4. NLP Preprocessing

Before training the models, I prepared the Arabic texts using the following steps:

- HTML and text cleaning.
- Arabic character normalization.
- Diacritics removal.
- Tokenization.
- Stopwords removal.
- Arabic stemming.
- Arabic lemmatization using Stanza.
- Vocabulary construction.
- Numerical encoding.
- Padding and truncation.

Technical terms such as CVE identifiers, IP
addresses, TCP/IP, and English cybersecurity
terminology were preserved during tokenization.

The main classification settings were:

| Parameter | Value |
|---|---:|
| Maximum sequence length | 128 |
| Minimum token frequency | 2 |
| Batch size | 32 |
| Number of classes | 5 |
| Random seed | 42 |

Vocabularies were constructed exclusively from
the training set.

## 5. Part I — Text Classification

### Implemented Architectures

I implemented four architectures with PyTorch to compare their performance on the same classification task:

- Recurrent Neural Network (RNN).
- Bidirectional RNN (BiRNN).
- Gated Recurrent Unit (GRU).
- Long Short-Term Memory (LSTM).

### Hyperparameter Optimization

I tested four configurations for each architecture, giving a total of 16 tuning experiments.

I varied the embedding size, hidden size, dropout, learning rate and weight decay.

I used early stopping and selected the models based on their validation macro F1-score.

### Best Tuned Classification Results

| Model | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| RNN | 32.95% | 30.10% |
| BiRNN | 36.74% | 31.65% |
| GRU | 37.12% | 33.40% |
| LSTM | 40.91% | 35.11% |

### Preprocessing Pipeline Comparison

After comparing the architectures, I used LSTM to study the impact of four preprocessing strategies. I kept the same hyperparameters and dataset splits to make the comparison fair.

| Pipeline | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| Baseline | 33.71% | 27.59% |
| Stopwords | 35.61% | 31.30% |
| Stemming | 49.24% | 42.31% |
| Lemmatization | 45.83% | 40.05% |

Among the four strategies, stemming gave me the best validation results.

Compared with the controlled baseline, stemming
improved validation accuracy by 15.53 percentage
points and macro F1 by 14.72 percentage points.

### Selected Model

| Metric | Value |
|---|---:|
| Architecture | LSTM |
| Preprocessing | Stemming |
| Vocabulary size | 2891 |
| Trainable parameters | 218629 |
| Best epoch | 11 |
| Training accuracy | 89.12% |
| Validation accuracy | 49.24% |
| Validation macro F1 | 42.31% |
| Test accuracy | 26.72% |
| Test macro precision | 25.07% |
| Test macro recall | 26.64% |
| Test macro F1 | 23.40% |

Although the validation results improved, the test results were much lower. This shows that the selected model still struggled with articles it had not seen during training.

### Evaluation Metrics

To evaluate the classification models, I used:

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Classification reports.
- Confusion matrices.

### Final Confusion Matrix

![Final Confusion Matrix](results/preprocessing/final_confusion_matrix.png)

## 6. Part II — Transformer Text Generation

For the second part, I fine-tuned a pretrained AraGPT2 model on the Arabic cybersecurity corpus. My goal was to see whether the model could generate text related to cybersecurity from an initial sentence.

### Fine-Tuning Results

| Epoch | Last Logged Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 6.7089 | 5.4544 |
| 2 | 5.7245 | 5.2250 |
| 3 | 5.4506 | 5.1792 |

The training loss values correspond to the last
logged training interval at or before each epoch
boundary, rather than the average loss per epoch.

The overall training loss was 6.420712.
Training completed in 105 optimization steps
and approximately 131.80 seconds.

![AraGPT2 Training Loss](results/figures/aragpt2_training_loss.png)

### Text Generation Evaluation

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| BLEU | 0.2712 | 0.0750 |
| Test Perplexity | 718.24 | 217.08 |

I noticed that fine-tuning reduced perplexity, but the BLEU score also decreased.

Generated continuations became more focused
on cybersecurity terminology in some examples,
but remained short and occasionally inaccurate.

This helped me understand that a lower language modeling loss does not necessarily mean that the generated text is better in every aspect.

BLEU was used for text generation evaluation,
while classification was evaluated using
classification-specific metrics.

## 7. Repository Structure

    Arabic-Cybersecurity-NLP/
    |
    |-- Lab3.ipynb
    |-- README.md
    |-- requirements.txt
    |-- .gitignore
    |
    |-- data/
    |   |-- splits/
    |
    |-- artifacts/
    |   |-- vocabulary.json
    |   |-- best_vocabulary.json
    |   |-- preprocessing_config.json
    |
    |-- models/
    |   |-- classification/
    |   |-- aragpt2/
    |
    |-- results/
        |-- figures/
        |-- reports/
        |-- training/
        |-- tuning/
        |-- preprocessing/

## 8. Installation and Execution

I worked on Google Colab with GPU acceleration and Python 3.13.16.

Install the required dependencies:

    pip install -r requirements.txt

The recorded PyTorch version is specific to
the CUDA environment used during the experiments.

A compatible PyTorch installation may be required
on other platforms.

Download the Arabic Stanza resources:

    import stanza
    stanza.download("ar")

Additional linguistic resources may be required
by the preprocessing cells.

Open Lab3.ipynb using Google Colab or Jupyter
and execute the notebook sections sequentially.

GPU acceleration is recommended for model
training and Transformer fine-tuning.

## 9. Saved Models and Data Availability

The repository contains the selected recurrent
classification models, preprocessing artifacts,
experimental results, and evaluation figures.

The large AraGPT2 model weights and intermediate
training checkpoints are excluded from GitHub
because of their size.

The AraGPT2 configuration and tokenizer alone
do not constitute a complete fine-tuned model.

The model can be recreated by running the
fine-tuning section of the notebook.

Collected source texts are subject to their
original redistribution terms. Dataset files
are excluded from public Git tracking until
these rights have been verified.

## 10. Limitations

While analyzing my results, I identified several limitations:

- Limited dataset size and source diversity.
- Imperfect relevance annotations.
- Differences between original scores and
  corrected labels for reviewed samples.
- Semantic overlap between classification classes.
- Out-of-vocabulary words.
- Overfitting of recurrent neural networks.
- Limited generalization to unseen articles.
- Experiments conducted with a single random seed.
- Previous inspection of test results.
- Short and occasionally inaccurate generated texts.

The selected model achieved 26.72% test accuracy.

The most frequent class in the test set represents
39.27% of test samples. This is a descriptive
test-set reference, not a train-derived baseline.

A majority-class classifier selected exclusively
from the training set achieves 11.34% test accuracy.

The experimental results should therefore
be interpreted as educational findings rather
than production-ready cybersecurity models.

## 11. Future Improvements

If I were to continue this project, I would focus on the following improvements:

- Collecting a larger and more diverse dataset.
- Improving annotation quality.
- Using pretrained Arabic word embeddings.
- Evaluating AraBERT-based classification.
- Exploring stronger regularization techniques.
- Running experiments with multiple random seeds.
- Using a new independent test set.
- Improving text generation evaluation.

## 12. Personal Synthesis

This lab helped me understand how to build an NLP project from the beginning, starting with web scraping and preparing Arabic texts, then training and evaluating models with PyTorch and preparing the artifacts needed to reuse them.

One of the parts I found interesting was comparing the preprocessing techniques. Arabic text processing is not just about removing stopwords: stemming and lemmatization can also affect what the model learns. In my experiments, stemming gave the best validation results with LSTM.

I also learned how to compare recurrent architectures, tune their hyperparameters and fine-tune a pretrained Transformer model. What I found particularly important was the difference between training, validation and test performance. A model can perform well during training without generalizing to new articles. This made me more aware of data leakage and the importance of reproducible experiments.

For text generation, I understood that a better perplexity does not necessarily mean a better BLEU score or more accurate generated text. Overall, this lab allowed me to connect the theoretical concepts of sequence models and Transformers with a practical Arabic NLP task related to cybersecurity.

## 13. Technologies

- Python
- PyTorch
- Hugging Face Transformers
- BeautifulSoup
- NLTK
- Stanza
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Google Colab
- Git and GitHub

## 14. References

- PyTorch: https://pytorch.org/
- Hugging Face: https://huggingface.co/
- Stanza: https://stanfordnlp.github.io/stanza/
- NLTK: https://www.nltk.org/
- Scikit-learn: https://scikit-learn.org/
- BeautifulSoup: https://www.crummy.com/software/BeautifulSoup/

---

Academic project — Kenza ABOUYAHIA, Deep Learning module, FST Tangier.
