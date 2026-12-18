# AutoML Studio

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=28&duration=3000&pause=1000&color=38BDF8&center=true&vCenter=true&width=700&lines=Welcome+to+AutoML+Studio;Build+ML+Models+Without+Coding;Upload.+Analyze.+Train.+Predict." alt="AutoML Studio"/>

### Machine Learning Made Simple.

A smart, web-based AutoML platform that transforms raw CSV datasets into trained machine learning models — without writing a single line of ML code.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/CodexxNinja/AutoML-Studio)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web_Framework-black?style=for-the-badge&logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

<br/>

<img src="https://media.giphy.com/media/qgQUggAC3Pfv687qPC/giphy.gif" width="450" alt="Coding animation"/>

</div>

---

## ✦ What is AutoML Studio?

AutoML Studio simplifies the complete machine learning workflow.

Instead of manually cleaning data, analyzing columns, selecting algorithms, and training models, users can perform everything through a single web application.

**Just upload a CSV file, select what you want to predict, and let AutoML Studio do the rest.**

<details>
<summary><b>Why AutoML Studio?</b></summary>

- No machine learning coding required.
- Automated data analysis and preprocessing.
- Multiple model training and comparison.
- Visual model evaluation.
- Beginner-friendly interface.

</details>

---

## ✦ Explore Its Capabilities

<div align="center">

### 01 / Data Understanding

</div>

| | |
|---|---|
| 📂 **CSV Upload** | Upload your dataset directly. |
| 🔍 **Automated EDA** | Analyze data types, missing values, duplicates, and outliers. |
| 💡 **Smart Insights** | Discover useful observations in plain English. |
| 📊 **Visual Analytics** | Explore charts and correlation patterns. |

<div align="center">

### 02 / Automated Machine Learning

</div>

| | |
|---|---|
| 🎯 **Target Selection** | Choose the column you want to predict. |
| 🤖 **Problem Detection** | Automatically identify classification or regression. |
| ⚙️ **Data Preprocessing** | Imputation, scaling, and categorical encoding. |
| 🧠 **Model Training** | Train and evaluate three model families. |
| 🏆 **Leaderboard** | Rank models using suitable evaluation metrics. |

<div align="center">

### 03 / Model Evaluation

</div>

| | |
|---|---|
| 📈 **Feature Importance** | Understand important predictive features. |
| 🎯 **Confusion Matrix** | Examine classification performance. |
| 📝 **Model Report** | Identify potential overfitting and class imbalance. |
| 💾 **Model Saving** | Save the best-performing model using Joblib. |

---

## ✦ The Workflow

<div align="center">

<img src="https://img.shields.io/badge/STEP_01-Upload_CSV-0EA5E9?style=for-the-badge"/>
<img src="https://img.shields.io/badge/STEP_02-Analyze_Data-0EA5E9?style=for-the-badge"/>
<img src="https://img.shields.io/badge/STEP_03-Select_Target-0EA5E9?style=for-the-badge"/>
<img src="https://img.shields.io/badge/STEP_04-Train_Models-0EA5E9?style=for-the-badge"/>
<img src="https://img.shields.io/badge/STEP_05-Compare_Results-0EA5E9?style=for-the-badge"/>
<img src="https://img.shields.io/badge/STEP_06-Save_Model-0EA5E9?style=for-the-badge"/>

</div>

```text
       ┌──────────────────────┐
       │    Upload Dataset    │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────────┐
       │  Automated EDA       │
       │  Smart Insights      │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────────┐
       │  Select Target       │
       │  Detect Problem Type │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────────┐
       │  Data Preprocessing  │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────────┐
       │   Train ML Models    │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────────┐
       │  Compare & Evaluate  │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────────┐
       │   Save Best Model    │
       └──────────────────────┘
```

---

## ✦ Machine Learning Engine

AutoML Studio supports three algorithm families.

<div align="center">

<img src="https://img.shields.io/badge/01-Linear_Regression_%2F_Logistic_Regression-2563EB?style=for-the-badge"/>
<br/>
<img src="https://img.shields.io/badge/02-Random_Forest-16A34A?style=for-the-badge"/>
<br/>
<img src="https://img.shields.io/badge/03-Decision_Tree-9333EA?style=for-the-badge"/>

</div>

The application selects the appropriate regression or classification variant where applicable, trains the models, and compares their performance.

### Automated preprocessing

- Missing values → Imputation
- Numerical features → Scaling
- Categorical features → Encoding
- Processing → Scikit-learn Pipeline

---

## ✦ Technology Stack

<div align="center">

**CORE TECHNOLOGIES**

<img src="https://skillicons.dev/icons?i=python,flask,html,css,js" alt="Core technologies"/>

<br/><br/>

**DATA SCIENCE & MACHINE LEARNING**

<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/Joblib-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white"/>

</div>

---

## ✦ Project Architecture

```text
AutoML-Studio/
│
├── app.py
│
├── eda_engine.py
├── ml_engine.py
├── report_engine.py
│
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── upload.html
│   ├── configure.html
│   └── results.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ✦ Getting Started

Get AutoML Studio running on your local machine.

**1. Clone the repository**

```bash
git clone https://github.com/CodexxNinja/AutoML-Studio.git
```

**2. Open the project directory**

```bash
cd AutoML-Studio
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment**

```powershell
.\venv\Scripts\Activate.ps1
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Launch AutoML Studio**

```bash
python app.py
```

<div align="center">

Open in your browser:

### http://127.0.0.1:5000

</div>

---

## ✦ What's Next?

Future development plans:

- [ ] Download trained models as `.joblib` files.
- [ ] Generate reusable Python prediction snippets.
- [ ] Display class-wise prediction probabilities.
- [ ] Integrate additional machine learning algorithms.
- [ ] Add hyperparameter optimization.
- [ ] Enhance model comparison and reporting.

---

## ✦ Meet the Developer

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=24&pause=1000&color=38BDF8&center=true&vCenter=true&width=450&lines=Varad+Paradkar;CSE+%7C+AI+%26+ML+Student;Learning+by+Building." alt="Developer"/>

**Computer Science Engineering | Artificial Intelligence & Machine Learning**

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-CodexxNinja-181717?style=for-the-badge&logo=github)](https://github.com/CodexxNinja)

</div>

---

<div align="center">

### If you like this project, give it a ⭐!

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,100:06B6D4&height=120&section=footer" width="100%" alt="Footer"/>

**AutoML Studio**

*Making Machine Learning Simpler, One Dataset at a Time.*

</div>
