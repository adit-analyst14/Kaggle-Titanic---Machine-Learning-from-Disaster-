# Kaggle-Titanic---Machine-Learning-from-Disaster-
This project was built for the Kaggle competition Titanic: Machine Learning from Disaster, which asks participants to predict which passengers survived the sinking.

Features
Title combined with passenger class
Ticket size and fare-per-person ranges
Age groups and a cabin indicator
Group survival among passengers sharing a ticket or surname
Results
Cross-validation accuracy: about 85% (10-fold, 3 repeats)
Kaggle public score: over 80%

Features and settings were chosen using cross-validation, so that figure is likely optimistic.

Run
Download train.csv and test.csv from the competition page into this folder.
pip install -r requirements.txt
python titanic_random_forest.py
