# Disaster Tweet Classification

## Table of Contents

- [Project Overview](#project-overview)
- [Data](#data)
- [Data Exploration](#data-exploration)
- [Data Preparation](#data-preparation)
- [Model Building](#model-building)
- [Model Evaluation](#model-evaluation)
- [Save Model](#save-model)
- [Load Model](#load-model)
- [How to Use](#how-to-use)
- [Contributing](#contributing)
- [Author](#author)

## Project Overview

Developed a sentiment analysis pipeline to classify disaster tweets, utilizing NLTK for text preprocessing and TF-IDF for feature extraction. Implemented a Naive Bayes classifier, targeting approximately 85% accuracy. Additionally, trained a deep learning LSTM model, achieving an accuracy of 85% on the tweets.


## Data

The dataset used for this project is sourced from [Kaggle](https://www.kaggle.com/competitions/nlp-getting-started/data). It consists of labeled tweets with information about whether they are related to a disaster or not.

## Data Exploration

The project starts with importing and exploring the dataset, including visualizations of the distribution of the number of tokens and the average token length in each text.

## Data Preparation

Text data preprocessing involves handling missing data, noise removal (removing URLs and stopwords), and balancing the target classes.

## Model Building

The project utilizes a pipeline that includes TF-IDF vectorization and a Naive Bayes classifier. Hyperparameter tuning is performed using Grid Search to find the best combination of hyperparameters.

## Model Evaluation

The final model is evaluated on a test set, and metrics such as accuracy, a classification report, and a confusion matrix are provided. The results are visualized for better interpretation.

## Save Model

The best-performing model is saved for future use. It can be loaded and used to classify new tweets.

## Load Model

The best-performing model is loaded for test on new data, to classify new tweets.

## How to Use

1. **Clone the repository:**
   ```bash
   git clone https://github.com/elsayedelmandoh/twitter_disaster_classifier.git

2. **Open the notebook:**
   twitter_disaster_classifier.ipynb

## Contributing

Contributions are welcome! If you have suggestions, improvements, or additional content to contribute, feel free to open issues, submit pull requests, or provide feedback. 

[![GitHub watchers](https://img.shields.io/github/watchers/elsayedelmandoh/naive-bayes-LSTM-for-sentiment-analysis-NLP-widebot.svg?style=social&label=Watch)](https://GitHub.com/elsayedelmandoh/naive-bayes-LSTM-for-sentiment-analysis-NLP-widebot/watchers/?WT.mc_id=academic-105485-koreyst)
[![GitHub forks](https://img.shields.io/github/forks/elsayedelmandoh/naive-bayes-LSTM-for-sentiment-analysis-NLP-widebot.svg?style=social&label=Fork)](https://GitHub.com/elsayedelmandoh/naive-bayes-LSTM-for-sentiment-analysis-NLP-widebot/network/?WT.mc_id=academic-105485-koreyst)
[![GitHub stars](https://img.shields.io/github/stars/elsayedelmandoh/naive-bayes-LSTM-for-sentiment-analysis-NLP-widebot.svg?style=social&label=Star)](https://GitHub.com/elsayedelmandoh/naive-bayes-LSTM-for-sentiment-analysis-NLP-widebot/stargazers/?WT.mc_id=academic-105485-koreyst)

## Author

This repository is maintained by Elsayed Elmandoh, an AI Engineer. You can connect with Elsayed on [LinkedIn and Twitter/X](https://linktr.ee/elsayedelmandoh) for updates and discussions related to Machine learning, deep learning and NLP.

Happy coding!

