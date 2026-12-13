# Swytch 2B: What Makes Work Work?

## 🏗️ **Project Overview**: Prediction Job Satisfaction From Person-Job Fit

This project is part of the Break Through Tech AI Program and was completed through the AI Studio, where we work with an industry partner to apply machine learning to a real world problem.

Our AI Studio host company is **Swytch**. The objective of this project is to predict job satisfaction using survey and occupational data, with a particular focus on **person job fit**, which is essentially how well an individual's work values and preferences align with the characteristics of their occupation. We are exploring data from sources such as the General Social Survey (GSS), Gallup, and O*NET to develop features and machine learning models that can help predict job satisfaction.

Job satisfaction can affect employee well being and engagement, which makes it a meaningful problem for both individuals and organizations. By investigating whether person job fit can improve predictions of job satisfaction beyond basic demographic and workplace factors, this project could provide insight into how the better alignment of workers and occupations can be identified and understood.

---

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                               |
|------------------|---------------|--------------------------------------------------------------------------|
| Jessica Liao     | @jessl314     | GSS EDA, modeling: 2018,2022 baseline + ONET and 'fit' features             |
| Aishwarya Ramesh | @ashram15     | GSS EDA, data preprocessing, modeling 2016-2024 baseline + ONET features    |     
| Angelina Binu    | @angbinu      | Gallup EDA, data preprocessing, baseline modeling                    |
| Miskatul Moon    | @miskatulmoon | exploratory data analysis (EDA), data preprocessing                      |
| Shiv Patel   | @shiv-355 | exploratory data analysis (EDA), data preprocessing                      |

Emails

| Name             | Emails        | 
|------------------|---------------|
| Jessica Liao     | jessica.liao995@gmail.com    |
| Aishwarya Ramesh | ashram1015@gmail.com         |   
| Angelina Binu    | angelinabinu648@gmail.com    |
| Miskatul Moon    | miskatulmoon@gmail.com       |
| Shiv Patel   | spate310@asu.edu       |


---

## 🎯 **Project Highlights**

- Merged 2016-2024 GSS data with O*NET and [INSERT YEARS] Gallup data with O*NET to create a comprehensive dataset for our modeling
- Developed machine learning models using Logistic Regression, Random Forest, Decision Tree, LightGBM, and Kera Neural Networks to address predicting job satisfaction.
- Achieved a 0.787 AUC with Random Forest and 0.92 F1 score with LightGBM by conducting a year subset experiment for GSS
- Generated valuable insights, such as that autonomy and advancement are top drivers of satisfaction, to inform buisness decisions at Swytch

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

---

## 📊 **Data Exploration**


Data Used and Exploratory Data Analysis

| Dataset          | Location      | Size & Role |
|------------------|---------------| -------------|
| GSS 2016-2024   |     |                     |
| GSS 2018, 2022 |       |     |
| ONET (FSU)   |   |     |
| Gallup  |       |    |

How we matched Gallup/GSS with ONET

Insights from your Exploratory Data Analysis (EDA)

Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)

GSS:
- developed a series of experiments using Logistic Regression, Random Forest, Decision Tree, LightGBM and Keras Neural Network
- AUC/F1 evaulation metrics, baseline performace
- 


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
- For GSS, no consistent personal work value features, which is why we experimented with a smaller subset of the data that had some job fit features
- 
* What would you do differently with more time/resources?
- explore other datasets such as the ISSP or NCSG that have more personal work value related features
- combine fit scoring analysis with feature analysis to see if we can improve our prediction even more.

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References**

https://claudepeppercenter.fsu.edu/onet-261/ 

---

## 🙏 **Acknowledgements**

Thank you to Coach Rajshri Jain, and Challenge Advisors Tim Liu and Jim Thompson for supporting us along the way!
