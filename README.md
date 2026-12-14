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
| Aishwarya Ramesh | @ashram15     | GSS EDA, data preprocessing, modeling 2016-2024 GSS baseline demographics + ONET features    |     
| Angelina Binu    | @angbinu      | Gallup EDA, data preprocessing, baseline and O*NET modeling, model evaluation and comparison |     
| Miskatul Moon    | @miskatulmoon | Gallup EDA, data preprocessing, baseline and O*NET modeling, person-job fit pipeline                  |
| Shiv Patel   | @shiv-355 | Gallup modeling with 'fit' features, model evaluation and comparison|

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

- Merged 2016-2024 GSS data with O*NET and Gallup data with O*NET to create a comprehensive dataset for our modeling
- Developed machine learning models using Logistic Regression, Random Forest, Decision Tree, LightGBM, and Keras Neural Networks to address predicting job satisfaction.
- Achieved a 0.787 AUC with Random Forest and 0.92 F1 score with LightGBM by conducting a year subset experiment of 2018+2022 for GSS
- Generated valuable insights, such as that autonomy and advancement are top drivers of satisfaction, to inform buisness decisions at Swytch.

---

## 👩🏽‍💻 **Setup and Installation**

1. Clone the repository:

   ```bash
   git clone git@github.com:Break-Through-Tech/Swytch-2B-predicting-job-satisfaction-from-person-job-fit.git
   cd Swytch-2B-predicting-job-satisfaction-from-person-job-fit
   ```

2. Set up and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Make the datasets available. The `data/` directory is not tracked by Git, so obtain the GSS data separately. The cleaning notebook needs the processed file at `data/interim/gss_2016_2024_all_cols.parquet`. To regenerate that file from the source data, place `gss7224_r3a.dta` at `data/raw/gss7224_r3a.dta`.

5. Run the GSS cleaning notebook from its directory so its relative dataset paths work:

   ```bash
   cd notebooks/gss_eda
   jupyter notebook GSS_cleaning.ipynb
   ```

   In Jupyter, run the notebook cells in order.

---

## 📊 **Data Exploration**


### **Data Used and Exploratory Data Analysis**

| Dataset          | Role | Source |
|------------------|---------------| -------------- |
| GSS 2016-2024   | Phase 1 of GSS Modeling, Experimenting with whether adding O*NET improves job satisfaction over just demographics   | [https://gss.norc.org/](https://gss.norc.org/), filter script: [`notebooks\gss_eda\filter_gss.py`](notebooks\gss_eda\filter_gss.py)  |
| GSS 2018, 2022 |  Phase 2 of GSS Modeling, Adding Job-Fit related features to models to see how much improvement is made on job satisfaction prediction     |  [https://gss.norc.org/](https://gss.norc.org/), filter script: [`notebooks\gss_eda\2018-2022\filter_gss20182022.py`](notebooks\gss_eda\2018-2022\filter_gss20182022.py) |
| ONET (FSU)   |  Streamlined GSS/Gallup matching with O*NET occupational values | [https://claudepeppercenter.fsu.edu/onet-261/](https://claudepeppercenter.fsu.edu/onet-261/)  |
| Gallup  |  Job Quality data which was used to experiment with how person-job fit is determined/scored and how that affects job satisfaction prediction    | [https://www.gallup.com/analytics/691241/american-job-quality-study.aspx](https://www.gallup.com/analytics/691241/american-job-quality-study.aspx) |

### **How we matched Gallup/GSS with ONET**

We wrote a matching script in Python that utilizes the FSU dataset.

### **Insights from your Exploratory Data Analysis (EDA)**

![Logistic Regression drivers of job satisfaction](presentation_visuals/03_logreg_drivers.png)

![Job Satisfaction by Occupation Field](presentation_visuals/01_occupation_satisfaction.png)

![Logistic Regression drivers of job satisfaction (2018-2022 data + job fit features)](presentation_visuals/06_teammate_models_comparison.png)

### **Challenges and assumptions when working with the dataset(s)**

- Challenge: class imbalance with a majority of people selecting satisfied or very satisfied. We added class weight balancing parameters to our models and adjusted thresholds to turn satisfaction into a binary variable
- Challenge: for GSS, there are no consistent personal work value features, chose to model with just 2018 and 2022 data as an experiment since it has job-fit related features from the QWL module
- Challenge: matching GSS/Gallup to O*NET codes, used FSU dataset to streamline process due to time constraints.

---

## 🧠 **Model Development**

GSS:
- developed a series of experiments using Logistic Regression, Random Forest, Decision Tree, LightGBM and Keras Neural Network
- AUC/F1 evaulation metrics, 80/20 split for training/test

Gallup:  
- developed a series of experiments using Logistic Regression, Random Forest, Keras Neural Network
- AUC/F1 evaluation metrics, 80/20 split for training/test
  
---

## 📈 **Results & Key Findings**

Gallup Results: [`modeling\output`](modeling\output)  
GSS Results (Jessica): [results](https://docs.google.com/spreadsheets/d/1rBE3LgzIAKX5BnWUqQ-NkC1qVPmCYkYGc6FHSdTqZ3w/edit?usp=sharing)
GSS Results (Aishwarya): [results](https://docs.google.com/document/d/1IZEQX58qWEjf3J0Sild_eYqITg8nifvrlSkVpun6iQs/edit?usp=sharing)  

Key Findings: [presentation](https://docs.google.com/presentation/d/1Mf8wqlfjqEHEtzDoljS1uQcfMXwn17cNB5Iusw7Zb04/edit?usp=sharing)

---

## 🚀 **Next Steps**

### **What are some of the limitations of your model?**  
- For GSS, no consistent personal work value features, which is why we experimented with a smaller subset of the data that had some job fit features

### **What would you do differently with more time/resources?**  
- explore other datasets such as the ISSP or NCSG that have more personal work value related features
- combine fit scoring analysis with feature analysis to see if we can improve our prediction even more.

---

## 🙏 **Acknowledgements**  

Thank you to Coach Rajshri Jain, and Challenge Advisors Tim Liu and Jim Thompson for supporting us along the way!

---

## 📄 **References**  

ONET: [https://www.onetcenter.org/database.html](https://www.onetcenter.org/database.html)  
QWL Overview: [https://gss.norc.org/quality-of-worklife.html](https://gss.norc.org/quality-of-worklife.html)
- for question/feature information, go the [GSS data explorer](https://gssdataexplorer.norc.org/variables/vfilter) and filter by Quality of Work Life Module  

---

## 📝 **License**

This project is licensed under the MIT License.

---
