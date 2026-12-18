# \<img src="[https://media.giphy.com/media/hvRJCLFzcasrR4ia7z/giphy.gif](https://media.giphy.com/media/hvRJCLFzcasrR4ia7z/giphy.gif)" width="30"> AutoML Studio

\<div align="center">

\<img src="[https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=25&duration=3000&pause=1000&color=36BCF7&center=true&vCenter=true&width=650&lines=Build+Machine+Learning+Models;Explore+Data+with+Smart+Insights;Train.+Compare.+Understand.;Machine+Learning+Without+Writing+Code](https://readme-typing-svg.demolab.com?font=Fira+Code\&weight=600\&size=25\&duration=3000\&pause=1000\&color=36BCF7\&center=true\&vCenter=true\&width=650\&lines=Build+Machine+Learning+Models;Explore+Data+with+Smart+Insights;Train.+Compare.+Understand.;Machine+Learning+Without+Writing+Code)." alt="Typing SVG" />

### Build. Train. Compare. Understand.

**Machine Learning Without Writing Code.**

\<br/>



\


\<br/>

\<img src="[https://media.giphy.com/media/qgQUggAC3Pfv687qPC/giphy.gif](https://media.giphy.com/media/qgQUggAC3Pfv687qPC/giphy.gif)" width="420" alt="Coding animation"/>

\</div>

---

## About The Project

AutoML Studio is a web-based machine learning platform that allows anyone to build and evaluate machine learning models directly from CSV datasets without writing code.

Upload your dataset, explore its insights, select a target column, and let AutoML Studio handle preprocessing, model training, evaluation, and comparison — all through a simple Flask web interface.

**The goal:** Make machine learning easier, faster, and more accessible.

---

## Features

\<div align="center">

| Feature | Description                                                                                     |
| :-----: | ----------------------------------------------------------------------------------------------- |
|    📂   | **CSV Upload** — Upload datasets directly through the web interface.                            |
|    🔍   | **Automated EDA** — Analyze data types, missing values, duplicates, outliers, and correlations. |
|    💡   | **Smart Insights** — Generate meaningful plain-English observations.                            |
|    📊   | **Data Visualization** — Explore datasets through informative charts.                           |
|    🤖   | **Auto Problem Detection** — Automatically detect classification or regression tasks.           |
|    ⚙️   | **Data Preprocessing** — Handle missing values, scaling, and categorical encoding.              |
|    🧠   | **Model Training** — Train three machine learning algorithms.                                   |
|    🏆   | **Model Leaderboard** — Compare and rank model performance.                                     |
|    📈   | **Feature Importance** — Understand important predictive features.                              |
|    🎯   | **Confusion Matrix** — Visualize classification performance.                                    |
|    📝   | **Model Report** — Identify potential overfitting and class imbalance.                          |
|    💾   | **Model Saving** — Save the best-performing model using Joblib.                                 |

\</div>

---

## How It Works

\<div align="center">

```text
       📂 Upload CSV Dataset
                |
                ▼
       🔍 Automated Data Analysis
                |
                ▼
       💡 Smart Insights & Charts
                |
                ▼
       🎯 Select Target Column
                |
                ▼
       🤖 Detect ML Problem Type
                |
                ▼
       ⚙️ Automatic Preprocessing
                |
                ▼
       🧠 Train Three ML Models
                |
                ▼
       🏆 Compare Model Performance
                |
                ▼
       📊 Explain & Evaluate Results
                |
                ▼
       💾 Save Best Model
```

\</div>

---

## Technology Stack

\<div align="center">

### Backend & Programming

\<img src="[https://skillicons.dev/icons?i=python,flask](https://skillicons.dev/icons?i=python,flask)" alt="Python and Flask"/>

### Data Science & Machine Learning

\<img src="[https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white](https://img.shields.io/badge/Pandas-150458?style=for-the-badge\&logo=pandas\&logoColor=white)" alt="Pandas"/>
\<img src="[https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white](https://img.shields.io/badge/NumPy-013243?style=for-the-badge\&logo=numpy\&logoColor=white)" alt="NumPy"/>
\<img src="[https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)" alt="Scikit-learn"/>
\<img src="[https://img.shields.io/badge/Joblib-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Joblib-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" alt="Joblib"/>

### Frontend & Visualization

\<img src="[https://skillicons.dev/icons?i=html,css,js](https://skillicons.dev/icons?i=html,css,js)" alt="HTML CSS JavaScript"/>
\<img src="[https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white](https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge\&logo=chartdotjs\&logoColor=white)" alt="Chart.js"/>

\</div>

---

## Machine Learning Algorithms

| Algorithm           | Application                 |
| ------------------- | --------------------------- |
| Linear Regression   | Regression                  |
| Logistic Regression | Classification              |
| Random Forest       | Classification & Regression |
| Decision Tree       | Classification & Regression |

The application trains the appropriate algorithms based on the detected problem type and ranks the resulting models using suitable evaluation metrics.

---

## Project Structure

```text
AutoML-Studio/
│
├── app.py                  # Flask application
├── eda_engine.py           # Exploratory Data Analysis
├── ml_engine.py            # ML training and evaluation
├── report_engine.py        # Automated model reports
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

## Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/CodexxNinja/AutoML-Studio.git
```

**2. Navigate to the project**

```bash
cd AutoML-Studio
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment**

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
python app.py
```

Open your browser:

`http://127.0.0.1:5000`

---

## Future Enhancements

- [ ] Download trained models in `.joblib` format.
- [ ] Provide reusable Python prediction snippets.
- [ ] Display class-wise prediction probabilities.
- [ ] Support additional machine learning algorithms.
- [ ] Add advanced hyperparameter tuning.
- [ ] Improve model comparison and reporting.

---

## Author

\<div align="center">

\<img src="[https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=22&pause=1000&color=36BCF7&center=true&vCenter=true&width=400&lines=Varad+Paradkar;CSE+%7C+AI+%26+ML+Student](https://readme-typing-svg.demolab.com?font=Fira+Code\&weight=500\&size=22\&pause=1000\&color=36BCF7\&center=true\&vCenter=true\&width=400\&lines=Varad+Paradkar;CSE+%7C+AI+%26+ML+Student)" alt="Author"/>



**Building projects. Exploring AI. Learning by creating.**

\</div>

---

\<div align="center">

### ⭐ If you find AutoML Studio useful, consider giving it a star!

\<img src="[https://capsule-render.vercel.app/api?type=waving&color=36BCF7&height=100&section=footer](https://capsule-render.vercel.app/api?type=waving\&color=36BCF7\&height=100\&section=footer)" width="100%" alt="Footer"/>

**AutoML Studio — Making Machine Learning Simpler, One Dataset at a Time.**

\</div>
