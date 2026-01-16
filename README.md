# RaisinsML 🍇

Machine Learning / Data Mining project for **binary classification of raisins** (`Besni` vs `Kecimen`) using the **Raisin Dataset**.

**Authors**
- Tomás Moreira Ferreira  
- Ana Isabel Rodrigues  

---

## 📊 Dataset
- 900 observations
- 7 numerical features (area, axis lengths, eccentricity, etc.)
- Binary target: `Class`
- 70% train / 30% test split

---

## 🧠 Methods
- LDA / QDA  
- Logistic Regression  
- K-Nearest Neighbours  
- Decision Trees  
- Bagging  
- Random Forest (standard + tuned)  
- Boosting (GBM, tuned variants)  
- Support Vector Machines (linear, radial, sigmoid)

---

## 📈 Evaluation
- Accuracy, Sensitivity, Specificity  
- Confusion Matrices  
- ROC Curves & AUC  
- Results computed on **train and test sets**

---

## 📁 Contents
- `Code/` – R scripts and datasets  
- `Images/` – ROC curves and plots  
- `RaisinClassificationReport.pdf` – Final report  
- `RaisinClassificationPPT.pdf` – Presentation slides  

---

## ▶️ How to Run
Open the R scripts in **RStudio**, install required packages, and run.  
Outputs (plots + tables) are generated automatically.

---

## 🎯 Goal
Compare classical, ensemble, and kernel-based models and analyze the impact of **model choice and hyperparameter tuning** on classification performance.