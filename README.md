# README: ANN OPTIMIZATION FOR MARKET SEGMENTATION

## Project Overview
This project implements an **Artificial Neural Network (ANN)** to predict customer churn for Otomoto. The ANN captures complex patterns in customer behavior, account characteristics, services, and billing information. The goal is to **support marketing segmentation** and retention campaigns by identifying at-risk customers.  

The project compares a **baseline ANN model** with **five optimized models** using different gradient-based optimizers: **SGD, Adam, RMSprop, Adagrad, and Adamax**. Performance is evaluated using **Accuracy, Precision, Recall, F1-score, ROC-AUC**, and **Confusion Matrices**.  

---

## Project Structure

| File / Folder | Description |
|---------------|------------|
| `teleconnect.csv` | Original dataset containing customer information (demographics, services, billing, churn). |
| `output/` | Folder where all visualizations (confusion matrices, comparison charts) are saved. |
| `otomoto_ann_opt_final.py` | Main Python script implementing the ANN, optimization, evaluation, and visualization. |
| `README.md` | Documentation for project setup, usage, and explanation. |

---

## Dataset
The dataset contains **7,043 customer records** and **21 features**, divided into four groups:  

1. **Customer Demographics** – `gender`, `SeniorCitizen`, `Partner`, `Dependents`.  
2. **Account & Relationship** – `tenure`, `Contract`, `PaperlessBilling`.  
3. **Services Subscribed** – `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.  
4. **Billing & Payment** – `MonthlyCharges`, `TotalCharges`, `PaymentMethod`.  

The target variable is `Churn` (binary: 1 = Yes, 0 = No).  

---

## Key Features of the Code

1. **Data Preparation**
   - Reads CSV and handles missing values (`TotalCharges`).  
   - Encodes categorical variables with one-hot encoding.  
   - Splits data: **training (80%)** and **testing (20%)**.  
   - Standardizes features using `StandardScaler`.  

2. **ANN Architecture**
   - **Input layer:** matches number of features.  
   - **Hidden layers:**  
     - Layer 1: 32 neurons, ReLU, Dropout 0.3.  
     - Layer 2: 16 neurons, ReLU, Dropout 0.2.  
   - **Output layer:** 1 neuron, sigmoid (binary probability).  

3. **Optimization**
   - Optimizers: **SGD, Adam, RMSprop, Adagrad, Adamax**.  
   - **Early stopping** monitors validation loss to prevent overfitting.  

4. **Training and Evaluation**
   - Validation split: 0.2.  
   - Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix.  

5. **Visualization**
   - Confusion matrices per optimizer.  
   - Bar charts: Accuracy, F1-Score, ROC-AUC.  
   - Line charts: Precision vs Recall.  
   - Value labels added.  
   - Saved to `output/`.  

6. **Results Comparison**
   - Summarizes baseline vs optimized models.  
   - Highlights numerical improvements and marketing relevance.  

---

## Setup Instructions

1. **Clone Repository**
   ```bash
   git clone <repository_url>
   cd <repository_folder>
   ```

2. **Install Dependencies**
   ```bash
   pip install pandas numpy matplotlib scikit-learn tensorflow
   ```

3. **Ensure Data is Available**
   - Place `teleconnect.csv` in the `data/` folder or update the path in the script:
     ```python
     df = pd.read_csv(r"C:\Users\User\Downloads\BAN6440 Module 6\data\teleconnect.csv")
     ```

4. **Run Script**
   ```bash
   python otomoto_ann_opt_final.py
   ```

5. **Outputs**
   - Console: Performance summary.  
   - `output/`: Confusion matrices and comparison charts.

---

## Practical Insights

- **Baseline vs Optimized:**  
  - Baseline Adam: Accuracy 0.813, Recall 0.550, F1-Score 0.609, ROC-AUC 0.854.  
  - Optimized SGD: Accuracy 0.818, Recall 0.584, F1-Score 0.630, ROC-AUC 0.858.  
  - **Impact:** Hundreds more churners correctly identified for retention campaigns.

- **Optimizer Choice:**  
  - SGD, Adam, Adagrad improve recall and F1-score consistently.  

- **Business Relevance:**  
  - Supports segmentation, retention, and marketing ROI optimization.  
  - Future enhancements: behavioral features, hybrid models, hyperparameter tuning, interpretability tools.

---

## Overall Insights (With Values)

1. **Incremental but meaningful gains**  
   Recall improved from 0.550 (baseline) to 0.584 (SGD/Adam/Adagrad), identifying ~239 additional churners in 7,043 customers (Verbeke et al., 2012).  

2. **Optimizer choice matters**  
   SGD achieved highest accuracy (0.818) and F1-score (0.630). Optimizers directly affect segmentation and campaign precision (Goodfellow et al., 2016).  

3. **Baseline model is robust**  
   Accuracy 0.813, Precision 0.683, ROC-AUC 0.854 — the architecture already captures key patterns (Aggarwal, 2018).  

4. **Marketing impact**  
   Improved recall translates to ~34 more detected churners per 1,000 customers, enabling better retention targeting and reduced revenue loss (Hair et al., 2019).  

---

## Recommendations for Future Improvements

1. Add **behavioral features** (app activity, streaming preferences).  
2. Use **hybrid models** (ANN + clustering or boosting).  
3. **Optimize hyperparameters and probability thresholds** (F1-score maximization).  
4. Implement **interpretability tools** (SHAP, LIME).  
5. **Continuous monitoring** and retraining to capture evolving customer behavior.  

---

## Final Conclusion

Optimization of Otomoto’s ANN with SGD, Adam, RMSprop, Adagrad, and Adamax **improved recall (0.550 → 0.584) and F1-score (0.609 → 0.630)**. Accuracy and ROC-AUC gains were small but meaningful.  

These improvements allow **more targeted retention campaigns**, better resource allocation, and **reduced revenue loss**. Baseline was robust, but further optimization and new features can enhance segmentation and marketing outcomes.

---

## References (APA 7 + URLs)

Aggarwal, C. C. (2018). *Neural networks and deep learning*. Springer. https://link.springer.com/book/10.1007/978-3-319-94463-0  

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://books.google.co.uk/books?id=jBm3DwAAQBAJ&printsec=frontcover  

Kotler, P., & Keller, K. L. (2016). *Marketing management* (15th ed.). Pearson. https://www.pearson.com/en-gb/subject-catalog/p/marketing-management-global-edition/P200000004661/9781292740812  

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR. https://arxiv.org/abs/1412.6980  

Molnar, C. (2022). *Interpretable machine learning* (2nd ed.). https://christophm.github.io/interpretable-ml-book/  

Verbeke, W., Martens, D., & Baesens, B. (2012). Social network analysis for customer churn prediction. *Applied Soft Computing, 12*(3), 1223–1233. https://www.sciencedirect.com/science/article/abs/pii/S1568494613003116  

Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019). *Multivariate data analysis* (8th ed.). Cengage.
```

