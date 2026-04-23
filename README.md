<p align="center">
  <img src="https://img.shields.io/badge/Duration-24_Hours-blue?style=for-the-badge&logo=clockify&logoColor=white" alt="24 Hours"/>
  <img src="https://img.shields.io/badge/Cost-$0_Free-green?style=for-the-badge&logo=google&logoColor=white" alt="Free"/>
  <img src="https://img.shields.io/badge/Platform-Google_Colab_+_Kaggle-orange?style=for-the-badge&logo=google-colab&logoColor=white" alt="Colab + Kaggle"/>
  <img src="https://img.shields.io/badge/No_LLMs-Traditional_AI/ML-purple?style=for-the-badge&logo=brain&logoColor=white" alt="No LLMs"/>
  <img src="https://img.shields.io/badge/Guided_By-Loaii_Abdalslam-red?style=for-the-badge&logo=superuser&logoColor=white" alt="Guided by Loaii Abdalslam"/>
</p>

# LAP-laybook: How to Become an AI Engineer in 24 Hours

### *A Zero-to-Hero Practical Playbook for Traditional AI/ML Engineering (No LLMs Required)*

> **Guided & Curated by [Loaii Abdalslam](https://github.com/loaiabdalslam)**
>
> *"You don't need GPT to be an AI Engineer. The real magic was always in the math, the data, and the models."*

---

## What This Playbook IS and IS NOT

| This Playbook IS | This Playbook IS NOT |
|---|---|
| A **24-hour intensive crash course** to get you coding AI | A replacement for a 4-year CS degree |
| **100% practical** - every hour has runnable code | A theoretical textbook |
| Built on **free tools** (Google Colab + Kaggle) | Something that requires a GPU cluster |
| Focused on **traditional AI/ML** that powers 90% of industry | An LLM/ChatGPT tutorial |
| A **guided path** with real projects and real datasets | A random collection of links |
| Designed to make you **job-ready** for AI Engineer roles | A guarantee you'll get hired tomorrow |

---

## Who Is This For?

- **Complete beginners** who want to break into AI
- **Software developers** who want to add AI/ML to their skillset
- **Students** looking for a structured, practical learning path
- **Career switchers** from any field into AI Engineering
- **Anyone** who believes they can learn AI in 24 focused hours

**Prerequisites:** Basic computer literacy. That's it. We start from zero.

---

## The 24-Hour Battle Plan

```
PHASE 1: THE FOUNDATION (Hours 1-6)
  |-- Hour 1-2: Python for AI (Your Weapon)
  |-- Hour 3-4: Data Toolkit (NumPy, Pandas, Matplotlib)
  |-- Hour 5-6: Math for AI (Just What You Need)

PHASE 2: MACHINE LEARNING (Hours 7-12)
  |-- Hour 7-8: ML Fundamentals & Scikit-Learn
  |-- Hour 9-10: Supervised Learning Deep Dive
  |-- Hour 11-12: Unsupervised Learning & Feature Engineering

PHASE 3: DEEP LEARNING (Hours 13-18)
  |-- Hour 13-14: Neural Networks from Scratch
  |-- Hour 15-16: Computer Vision (CNNs)
  |-- Hour 17-18: NLP Without LLMs

PHASE 4: REAL-WORLD AI ENGINEERING (Hours 19-24)
  |-- Hour 19-20: Time Series, Recommenders & Anomaly Detection
  |-- Hour 21-22: Model Deployment & MLOps
  |-- Hour 23-24: Capstone Project & Portfolio
```

---

## Before You Start: Setup (15 minutes)

### Google Colab Setup
1. Go to [Google Colab](https://colab.research.google.com/)
2. Sign in with your Google account
3. Click **"New Notebook"** - you're ready to code!

### Kaggle Setup
1. Go to [Kaggle](https://www.kaggle.com/)
2. Create a free account
3. Go to **Account Settings** > Create **API Token** (you'll need this later)
4. Explore [Kaggle Learn](https://www.kaggle.com/learn) - bookmark it!

### Your First Colab Test
```python
# Run this in Google Colab to verify everything works
import sys
print(f"Python Version: {sys.version}")
print("Google Colab is ready!")
print("Let's become an AI Engineer in 24 hours!")
```

### Google Colab Pro Tips (Bookmark This!)

```python
# === COLAB ESSENTIAL TIPS ===

# 1. Enable FREE GPU: Runtime > Change runtime type > T4 GPU
#    You get ~12 hours of continuous GPU per session

# 2. Mount Google Drive (save your work!)
from google.colab import drive
drive.mount('/content/drive')

# 3. Check your GPU allocation
!nvidia-smi

# 4. Install any package
!pip install xgboost lightgbm -q

# 5. Check TensorFlow/PyTorch GPU support
import tensorflow as tf
print(f"TF GPU: {tf.config.list_physical_devices('GPU')}")

import torch
print(f"PyTorch GPU: {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# 6. Download files to your computer
from google.colab import files
files.download('model.pkl')

# 7. Upload files from your computer
uploaded = files.upload()

# 8. Save models to Drive (survives disconnection!)
import pickle
pickle.dump(model, open('/content/drive/MyDrive/models/my_model.pkl', 'wb'))

# 9. Use Colab Secrets for API keys (click key icon in left sidebar)
from google.colab import userdata
# api_key = userdata.get('MY_API_KEY')

# 10. Time your code
%%time
# your code here

# 11. TensorBoard in Colab
%load_ext tensorboard
%tensorboard --logdir logs

# 12. Load Kaggle datasets directly
!pip install kaggle -q
!mkdir -p ~/.kaggle
# Upload your kaggle.json API token first
!kaggle datasets download -d mlg-ulb/creditcardfraud
```

> **Important:** Colab disconnects after ~90 min of inactivity. Keep the browser tab open and save important work to Google Drive!

---

# PHASE 1: THE FOUNDATION (Hours 1-6)

---

## Hour 1-2: Python for AI Engineers

> *You don't need to master Python. You need to master the Python that AI uses.*

### Learning Objectives
- [ ] Python data types, loops, functions
- [ ] List comprehensions & lambda functions
- [ ] Object-oriented basics (classes)
- [ ] File I/O and working with data

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **Kaggle: Intro to Python** | Kaggle Learn | 5 hrs (we do 1.5) | [Start Course](https://www.kaggle.com/learn/python) |
| **Python for Data Science - Full Course** | YouTube (freeCodeCamp) | 12 hrs (watch 2x speed, key parts) | [Watch](https://www.youtube.com/watch?v=LHBE6Q9XlzI) |
| **Google's Python Class** | Google Developers | 2 days (skim key parts) | [Read](https://developers.google.com/edu/python) |
| **Python Crash Course for AI** | Colab Notebook | 1 hr | See code below |

### Hands-On Code: Python for AI Crash Course

Open a **new Google Colab notebook** and run each cell:

```python
# =============================================================
# HOUR 1-2: PYTHON FOR AI - CRASH COURSE
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# --- 1. Variables & Data Types ---
name = "AI Engineer"
hours_to_learn = 24
is_motivated = True
skills = ["python", "numpy", "pandas", "sklearn", "tensorflow"]

print(f"Goal: Become an {name} in {hours_to_learn} hours")
print(f"Skills to learn: {skills}")
print(f"Motivated? {is_motivated}")
```

```python
# --- 2. Lists, Dicts, and Comprehensions ---
# These are THE most used Python features in AI/ML

# List comprehension - used everywhere in data processing
squares = [x**2 for x in range(10)]
even_squares = [x**2 for x in range(10) if x % 2 == 0]
print(f"Squares: {squares}")
print(f"Even squares: {even_squares}")

# Dictionary - used for configs, hyperparameters, results
model_config = {
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": 32,
    "optimizer": "adam"
}

# Nested comprehension - flatten 2D to 1D (common in data processing)
matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
flat = [num for row in matrix for num in row]
print(f"Flattened: {flat}")
```

```python
# --- 3. Functions & Lambda (Used constantly in ML pipelines) ---

def calculate_accuracy(correct, total):
    """Simple accuracy calculator"""
    return (correct / total) * 100

# Lambda functions - used in pandas .apply(), sorting, callbacks
normalize = lambda x: (x - min(x)) / (max(x) - min(x))
data = [10, 20, 30, 40, 50]
normalized = normalize(data)
print(f"Normalized: {normalized}")

# *args and **kwargs - used in ML framework function signatures
def train_model(model_name, **hyperparams):
    print(f"\nTraining {model_name} with:")
    for param, value in hyperparams.items():
        print(f"  {param} = {value}")

train_model("RandomForest", n_estimators=100, max_depth=10, random_state=42)
```

```python
# --- 4. Classes (Used for custom models, data loaders, pipelines) ---

class SimpleNeuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def activate(self, inputs):
        total = sum(w * x for w, x in zip(self.weights, inputs))
        return 1 if total + self.bias > 0 else 0

# Create a simple neuron (AND gate)
neuron = SimpleNeuron(weights=[1, 1], bias=-1.5)
print("Simple AND Gate Neuron:")
print(f"  0 AND 0 = {neuron.activate([0, 0])}")
print(f"  0 AND 1 = {neuron.activate([0, 1])}")
print(f"  1 AND 0 = {neuron.activate([1, 0])}")
print(f"  1 AND 1 = {neuron.activate([1, 1])}")
```

```python
# --- 5. File I/O and Data Handling ---
import json
import csv

# JSON - used for model configs, API responses
config = {"model": "RandomForest", "accuracy": 0.95}
with open("config.json", "w") as f:
    json.dump(config, f, indent=2)

with open("config.json", "r") as f:
    loaded = json.load(f)
    print(f"Loaded config: {loaded}")

# CSV basics (before we learn pandas)
data = [["Name", "Score"], ["Model_A", 0.92], ["Model_B", 0.87]]
with open("results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(data)

print("Files saved! In real AI work, we'll use pandas instead of csv module.")
```

### Mini-Project: Data Type Classifier
```python
# Build a simple rule-based classifier (no ML yet!)
def classify_data_type(value):
    if isinstance(value, bool):
        return "boolean"
    elif isinstance(value, int):
        return "integer"
    elif isinstance(value, float):
        return "float"
    elif isinstance(value, str):
        if value.replace(".", "").isdigit():
            return "numeric_string"
        return "text"
    elif isinstance(value, list):
        return "array"
    elif isinstance(value, dict):
        return "object"
    return "unknown"

test_values = [42, 3.14, "hello", True, [1,2,3], {"a": 1}, "3.14"]
for val in test_values:
    print(f"  {str(val):15} -> {classify_data_type(val)}")
```

### Kaggle Exercise
> Complete the **first 3 exercises** of [Kaggle's Python Course](https://www.kaggle.com/learn/python)

---

## Hour 3-4: The Data Toolkit (NumPy + Pandas + Matplotlib)

> *NumPy is your calculator. Pandas is your spreadsheet. Matplotlib is your canvas. Together, they're 80% of AI work.*

### Learning Objectives
- [ ] NumPy arrays, operations, broadcasting
- [ ] Pandas DataFrames, loading data, cleaning
- [ ] Matplotlib & Seaborn visualization
- [ ] Exploratory Data Analysis (EDA)

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **Kaggle: Intro to Pandas** | Kaggle Learn | 4 hrs (we do 1 hr) | [Start Course](https://www.kaggle.com/learn/pandas) |
| **Kaggle: Data Visualization** | Kaggle Learn | 4 hrs (we do 1 hr) | [Start Course](https://www.kaggle.com/learn/data-visualization) |
| **NumPy in 15 Minutes** | YouTube (Code With John) | 15 min | [Watch](https://www.youtube.com/watch?v=uRsE5WGiKWo) |
| **10 Minutes to Pandas** | Official Docs | 10 min | [Read](https://pandas.pydata.org/docs/user_guide/10min.html) |
| **Python Data Science Handbook** | Free Online Book | Reference | [Read](https://jakevdp.github.io/PythonDataScienceHandbook/) |

### Hands-On Code: Data Toolkit Crash Course

```python
# =============================================================
# HOUR 3-4: DATA TOOLKIT - NumPy, Pandas, Matplotlib
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# --- NUMPY: The Foundation of ALL AI/ML in Python ---
import numpy as np

# Creating arrays
arr = np.array([1, 2, 3, 4, 5])
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
zeros = np.zeros((3, 3))
ones = np.ones((2, 4))
random = np.random.randn(3, 3)  # Normal distribution - used EVERYWHERE in ML

print("Array:", arr)
print("Matrix shape:", matrix.shape)
print("Random matrix:\n", random)
```

```python
# --- NumPy Operations (These ARE machine learning) ---

# Dot product - THE fundamental operation in neural networks
weights = np.array([0.5, -0.3, 0.8])
inputs = np.array([1.0, 2.0, 3.0])
output = np.dot(weights, inputs)
print(f"Dot product (neuron output): {output}")

# Broadcasting - NumPy's superpower
data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
# Normalize each column (feature scaling - crucial in ML!)
mean = data.mean(axis=0)
std = data.std(axis=0)
normalized = (data - mean) / std
print(f"\nOriginal:\n{data}")
print(f"Normalized (z-score):\n{normalized}")

# Matrix operations
A = np.random.randn(3, 4)
B = np.random.randn(4, 2)
C = A @ B  # Matrix multiplication (@ operator)
print(f"\nMatrix multiply: {A.shape} @ {B.shape} = {C.shape}")
```

```python
# --- PANDAS: Your Data Swiss Army Knife ---
import pandas as pd

# Load a real dataset from the internet
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("="*50)
print("TITANIC DATASET - Real AI Engineering EDA")
print("="*50)

# Basic exploration - ALWAYS do this first
print(f"\nShape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nStatistics:\n{df.describe()}")
```

```python
# --- Pandas Data Manipulation (Essential AI Skills) ---

# Filtering
survivors = df[df['Survived'] == 1]
print(f"Survivors: {len(survivors)} out of {len(df)}")

# Group by - used for feature analysis
survival_by_class = df.groupby('Pclass')['Survived'].mean()
print(f"\nSurvival rate by class:\n{survival_by_class}")

# Feature engineering (creating new features from existing ones)
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.')

print(f"\nNew features created:")
print(df[['Name', 'FamilySize', 'IsAlone', 'Title']].head(10))
```

```python
# --- MATPLOTLIB + SEABORN: Visualization ---
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Titanic Dataset - Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Plot 1: Survival by Class
sns.barplot(data=df, x='Pclass', y='Survived', ax=axes[0, 0], palette='viridis')
axes[0, 0].set_title('Survival Rate by Passenger Class')
axes[0, 0].set_xlabel('Class')
axes[0, 0].set_ylabel('Survival Rate')

# Plot 2: Age Distribution
axes[0, 1].hist(df['Age'].dropna(), bins=30, color='steelblue', edgecolor='black')
axes[0, 1].set_title('Age Distribution')
axes[0, 1].set_xlabel('Age')
axes[0, 1].set_ylabel('Count')

# Plot 3: Survival by Gender
sns.barplot(data=df, x='Sex', y='Survived', ax=axes[1, 0], palette='Set2')
axes[1, 0].set_title('Survival Rate by Gender')

# Plot 4: Fare Distribution
sns.boxplot(data=df, x='Pclass', y='Fare', ax=axes[1, 1], palette='pastel')
axes[1, 1].set_title('Fare Distribution by Class')

plt.tight_layout()
plt.savefig('titanic_eda.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA complete! Plot saved as titanic_eda.png")
```

### Mini-Project: Complete EDA Pipeline
```python
# Build a reusable EDA function - your first AI engineering tool!
def quick_eda(df, target_col=None):
    """Automated EDA - something every AI engineer builds"""
    print("="*60)
    print(f"DATASET OVERVIEW")
    print("="*60)
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    print(f"\nColumn Types:")
    print(f"  Numeric:     {len(df.select_dtypes(include='number').columns)}")
    print(f"  Categorical: {len(df.select_dtypes(include='object').columns)}")
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        for col, count in missing.items():
            print(f"  {col}: {count} ({count/len(df)*100:.1f}%)")
    else:
        print("  None!")

    if target_col and target_col in df.columns:
        print(f"\nTarget Variable '{target_col}' Distribution:")
        print(df[target_col].value_counts())

    print(f"\nCorrelation with target (numeric cols):")
    if target_col:
        numeric_df = df.select_dtypes(include='number')
        if target_col in numeric_df.columns:
            corr = numeric_df.corr()[target_col].sort_values(ascending=False)
            print(corr)

# Use it!
quick_eda(df, target_col='Survived')
```

### Kaggle Exercises
> Complete the **first 3 exercises** of:
> - [Kaggle Pandas Course](https://www.kaggle.com/learn/pandas)
> - [Kaggle Data Visualization Course](https://www.kaggle.com/learn/data-visualization)

---

## Hour 5-6: Mathematics for AI (Just What You Need)

> *You don't need a math PhD. You need to understand 4 concepts deeply: vectors, matrices, derivatives, and probability.*

### Learning Objectives
- [ ] Vectors, matrices, and their operations
- [ ] Basic calculus: derivatives and gradients
- [ ] Probability & statistics fundamentals
- [ ] How math connects to ML algorithms

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **3Blue1Brown: Essence of Linear Algebra** | YouTube | 3.5 hrs (watch 2x) | [Watch Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) |
| **3Blue1Brown: Essence of Calculus** | YouTube | 3 hrs (watch 2x) | [Watch Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) |
| **StatQuest: Statistics Fundamentals** | YouTube | 2 hrs (key videos) | [Watch Playlist](https://www.youtube.com/playlist?list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9) |
| **Khan Academy: Linear Algebra** | Khan Academy | Reference | [Start](https://www.khanacademy.org/math/linear-algebra) |
| **Mathematics for Machine Learning (Book)** | Free Online | Reference | [Read](https://mml-book.github.io/) |
| **Seeing Theory (Interactive Stats)** | Brown University | 30 min | [Explore](https://seeing-theory.brown.edu/) |

### Hands-On Code: Math for AI Visualized

```python
# =============================================================
# HOUR 5-6: MATH FOR AI - Only What You Need
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

import numpy as np
import matplotlib.pyplot as plt

# --- LINEAR ALGEBRA: The Language of AI ---

# Vectors = Data points, features, weights
feature_vector = np.array([age := 25, income := 50000, score := 85])
weight_vector = np.array([0.3, 0.00001, 0.5])

# Dot product = How a neuron makes decisions
prediction = np.dot(feature_vector, weight_vector)
print(f"Feature vector: {feature_vector}")
print(f"Weight vector: {weight_vector}")
print(f"Prediction (dot product): {prediction:.4f}")

# Matrix multiplication = Transforming data through layers
# Input: 3 samples, 4 features -> Layer: 4 inputs, 2 outputs
X = np.random.randn(3, 4)  # 3 data samples, 4 features each
W = np.random.randn(4, 2)  # Weight matrix (4 inputs -> 2 outputs)
b = np.random.randn(1, 2)  # Bias

output = X @ W + b  # This IS a neural network layer!
print(f"\nNeural network layer:")
print(f"  Input shape:  {X.shape} (3 samples, 4 features)")
print(f"  Weight shape: {W.shape} (4 inputs, 2 outputs)")
print(f"  Output shape: {output.shape} (3 samples, 2 outputs)")
```

```python
# --- CALCULUS: How AI Learns ---

# The derivative tells us which direction to adjust weights
# Let's visualize gradient descent!

def loss_function(x):
    """Simple loss: (x-3)^2 + 1"""
    return (x - 3)**2 + 1

def gradient(x):
    """Derivative of loss: 2*(x-3)"""
    return 2 * (x - 3)

# Gradient Descent - THE core algorithm of ALL AI learning
x = -2.0  # Start far from minimum
learning_rate = 0.1
history = [(x, loss_function(x))]

for step in range(20):
    grad = gradient(x)
    x = x - learning_rate * grad
    history.append((x, loss_function(x)))

# Visualize the journey
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Loss landscape with gradient descent path
x_range = np.linspace(-3, 8, 100)
ax1.plot(x_range, loss_function(x_range), 'b-', linewidth=2, label='Loss Function')
path_x = [h[0] for h in history]
path_y = [h[1] for h in history]
ax1.plot(path_x, path_y, 'ro-', markersize=6, label='Gradient Descent Path')
ax1.set_title('Gradient Descent Visualization', fontsize=14, fontweight='bold')
ax1.set_xlabel('Parameter Value (x)')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Loss over time
ax2.plot(range(len(history)), path_y, 'g-o', markersize=4)
ax2.set_title('Loss Over Training Steps', fontsize=14, fontweight='bold')
ax2.set_xlabel('Step')
ax2.set_ylabel('Loss')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gradient_descent.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nStarted at x={history[0][0]:.2f} (loss={history[0][1]:.2f})")
print(f"Ended at x={history[-1][0]:.4f} (loss={history[-1][1]:.4f})")
print(f"True minimum at x=3.0 (loss=1.0)")
```

```python
# --- PROBABILITY & STATISTICS: The Decision Framework ---

from scipy import stats

# Normal Distribution - the most important distribution in ML
np.random.seed(42)
data = np.random.normal(loc=100, scale=15, size=1000)  # IQ-like distribution

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: Histogram with normal curve
axes[0].hist(data, bins=30, density=True, alpha=0.7, color='steelblue', edgecolor='black')
x_range = np.linspace(50, 150, 100)
axes[0].plot(x_range, stats.norm.pdf(x_range, 100, 15), 'r-', linewidth=2)
axes[0].set_title('Normal Distribution')
axes[0].set_xlabel('Value')
axes[0].set_ylabel('Density')

# Plot 2: Correlation - the key to feature selection
x = np.random.randn(100)
y_correlated = 2 * x + np.random.randn(100) * 0.5
y_uncorrelated = np.random.randn(100)
axes[1].scatter(x, y_correlated, alpha=0.5, label=f'Correlated (r={np.corrcoef(x, y_correlated)[0,1]:.2f})')
axes[1].scatter(x, y_uncorrelated, alpha=0.5, label=f'Uncorrelated (r={np.corrcoef(x, y_uncorrelated)[0,1]:.2f})')
axes[1].set_title('Correlation')
axes[1].legend()

# Plot 3: Bayes' Theorem Visualization
# P(Disease|Positive Test) - classic ML application
prior = 0.01  # 1% disease rate
sensitivity = 0.95  # True positive rate
specificity = 0.90  # True negative rate
false_positive = 1 - specificity

# Bayes' theorem
p_positive = sensitivity * prior + false_positive * (1 - prior)
posterior = (sensitivity * prior) / p_positive

categories = ['Prior\n(Disease Rate)', 'P(Positive|Disease)\n(Sensitivity)', 'P(Disease|Positive)\n(Posterior)']
values = [prior, sensitivity, posterior]
colors = ['#ff9999', '#99ff99', '#9999ff']
bars = axes[2].bar(categories, values, color=colors, edgecolor='black')
axes[2].set_title("Bayes' Theorem in Medicine")
axes[2].set_ylabel('Probability')
for bar, val in zip(bars, values):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{val:.2%}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('math_for_ai.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nKey Insight - Bayes' Theorem:")
print(f"  Even with 95% sensitivity, if only 1% have the disease,")
print(f"  a positive test means only {posterior:.1%} chance of disease!")
print(f"  This is why ML models need more than just accuracy.")
```

### Key Math Cheat Sheet for AI
```
LINEAR ALGEBRA (used in: neural networks, PCA, SVD)
  - Vectors: features, weights, embeddings
  - Matrices: data, weight layers, transformations
  - Dot product: similarity, neuron output
  - Matrix multiply: layer computation
  - Eigenvalues: PCA, dimensionality reduction

CALCULUS (used in: training/optimization)
  - Derivatives: rate of change, gradients
  - Chain rule: backpropagation
  - Gradient descent: finding optimal weights
  - Partial derivatives: multi-variable optimization

PROBABILITY (used in: Bayesian ML, evaluation, uncertainty)
  - Bayes' theorem: classification, naive bayes
  - Normal distribution: data modeling, initialization
  - Conditional probability: prediction
  - Expectation & variance: model evaluation

STATISTICS (used in: data analysis, hypothesis testing)
  - Mean, median, std: data understanding
  - Correlation: feature selection
  - Hypothesis testing: A/B tests, model comparison
  - Confidence intervals: prediction uncertainty
```

---

# PHASE 2: MACHINE LEARNING (Hours 7-12)

---

## Hour 7-8: Machine Learning Fundamentals & Scikit-Learn

> *Machine Learning is not magic. It's pattern recognition with math. And Scikit-Learn makes it one line of code.*

### Learning Objectives
- [ ] What is ML? Supervised vs Unsupervised vs Reinforcement
- [ ] The ML pipeline: data -> preprocess -> train -> evaluate -> predict
- [ ] Scikit-Learn basics: fit, predict, score
- [ ] Train/test split, cross-validation, overfitting

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **Kaggle: Intro to Machine Learning** | Kaggle Learn | 3 hrs | [Start Course](https://www.kaggle.com/learn/intro-to-machine-learning) |
| **Kaggle: Intermediate Machine Learning** | Kaggle Learn | 4 hrs | [Start Course](https://www.kaggle.com/learn/intermediate-machine-learning) |
| **Google ML Crash Course** | Google | 15 hrs (skim key parts) | [Start](https://developers.google.com/machine-learning/crash-course) |
| **StatQuest: ML Fundamentals** | YouTube | 2 hrs | [Watch](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) |
| **Scikit-Learn Official Tutorial** | Scikit-Learn | 1 hr | [Read](https://scikit-learn.org/stable/tutorial/index.html) |
| **fast.ai: Practical ML** | fast.ai | Full course | [Start](https://course.fast.ai/) |

### Hands-On Code: Your First ML Pipeline

```python
# =============================================================
# HOUR 7-8: MACHINE LEARNING FUNDAMENTALS
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# Install/import everything you need
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
```

```python
# --- STEP 1: Data Preprocessing (The most important skill!) ---

# Handle missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)  # Too many missing

# Feature engineering
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.')
df['Title'] = df['Title'].replace(['Lady','Countess','Capt','Col','Don','Dr',
                                     'Major','Rev','Sir','Jonkheer','Dona'], 'Rare')
df['Title'] = df['Title'].replace(['Mlle','Ms'], 'Miss')
df['Title'] = df['Title'].replace('Mme', 'Mrs')

# Encode categorical variables
label_encoders = {}
for col in ['Sex', 'Embarked', 'Title']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Select features
features = ['Pclass', 'Sex', 'Age', 'Fare', 'FamilySize', 'IsAlone', 'Embarked', 'Title']
X = df[features]
y = df['Survived']

print(f"Features: {features}")
print(f"X shape: {X.shape}, y shape: {y.shape}")
print(f"Target distribution:\n{y.value_counts()}")
```

```python
# --- STEP 2: Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (important for some algorithms!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
```

```python
# --- STEP 3: Train Multiple Models & Compare ---

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    # Use scaled data for Logistic Regression, raw for tree-based
    X_tr = X_train_scaled if 'Logistic' in name else X_train
    X_te = X_test_scaled if 'Logistic' in name else X_test

    # Train
    model.fit(X_tr, y_train)

    # Predict
    y_pred = model.predict(X_te)

    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_tr, y_train, cv=5)

    results[name] = {
        'accuracy': accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }

    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
```

```python
# --- STEP 4: Visualize Results ---

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Model Comparison
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]
cv_means = [results[m]['cv_mean'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35
bars1 = axes[0].bar(x - width/2, accuracies, width, label='Test Accuracy', color='steelblue')
bars2 = axes[0].bar(x + width/2, cv_means, width, label='CV Mean', color='coral')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Model Comparison')
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_names, rotation=15)
axes[0].legend()
axes[0].set_ylim(0.7, 0.9)

# Plot 2: Confusion Matrix (Best Model)
best_model = models['Random Forest']
y_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
axes[1].set_title('Confusion Matrix (Random Forest)')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

# Plot 3: Feature Importance
importances = best_model.feature_importances_
indices = np.argsort(importances)[::-1]
axes[2].barh(range(len(features)), importances[indices], color='teal')
axes[2].set_yticks(range(len(features)))
axes[2].set_yticklabels([features[i] for i in indices])
axes[2].set_title('Feature Importance (Random Forest)')
axes[2].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('ml_fundamentals.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Kaggle Competition: Your First Submission!
```python
# Make a real Kaggle submission for the Titanic competition!
# Go to: https://www.kaggle.com/competitions/titanic

# Download test data
test_url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
# In a real Kaggle submission, you'd use the actual test.csv from the competition

print("\n" + "="*50)
print("NEXT STEP: Submit to Kaggle!")
print("="*50)
print("1. Go to kaggle.com/competitions/titanic")
print("2. Join the competition")
print("3. Download the test.csv")
print("4. Apply the same preprocessing")
print("5. Predict with your best model")
print("6. Submit! Your first AI competition!")
```

---

## Hour 9-10: Supervised Learning Deep Dive

> *Regression predicts numbers. Classification predicts categories. Together they solve 80% of business problems.*

### Learning Objectives
- [ ] Linear & Polynomial Regression
- [ ] Classification: SVM, KNN, Gradient Boosting
- [ ] Hyperparameter tuning (GridSearch, RandomSearch)
- [ ] Model evaluation: ROC/AUC, precision/recall

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **StatQuest: Linear Regression** | YouTube | 20 min | [Watch](https://www.youtube.com/watch?v=PaFPbb66DxQ) |
| **StatQuest: Random Forest** | YouTube | 20 min | [Watch](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ) |
| **StatQuest: XGBoost** | YouTube | 30 min | [Watch](https://www.youtube.com/watch?v=OtD8wVaFm6E) |
| **Kaggle: Housing Prices Competition** | Kaggle | 2 hrs | [Start](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) |
| **Scikit-Learn Algorithm Cheat Sheet** | Scikit-Learn | Reference | [View](https://scikit-learn.org/stable/tutorial/machine_learning_map/index.html) |

### Hands-On Code: Regression & Advanced Classification

```python
# =============================================================
# HOUR 9-10: SUPERVISED LEARNING DEEP DIVE
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               GradientBoostingClassifier)
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (mean_squared_error, r2_score, roc_curve, auc,
                              precision_recall_curve, f1_score)
import warnings
warnings.filterwarnings('ignore')

# --- REGRESSION: Predicting House Prices ---
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target

print("California Housing Dataset")
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
print(f"\nFeatures: {list(X.columns)}")
print(f"Target (Median House Value): ${y.mean()*100000:.0f} average")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

```python
# --- Train Multiple Regression Models ---

reg_models = {
    'Linear Regression': LinearRegression(),
    'Ridge (L2)': Ridge(alpha=1.0),
    'Lasso (L1)': Lasso(alpha=0.01),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

reg_results = {}
for name, model in reg_models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    reg_results[name] = {'RMSE': rmse, 'R2': r2}
    print(f"{name:25s} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Model comparison
names = list(reg_results.keys())
r2_scores = [reg_results[n]['R2'] for n in names]
colors = ['#ff9999' if r < 0.7 else '#99ff99' if r > 0.8 else '#ffff99' for r in r2_scores]
axes[0].barh(names, r2_scores, color=colors, edgecolor='black')
axes[0].set_title('Regression Model Comparison (R2 Score)')
axes[0].set_xlabel('R2 Score')

# Actual vs Predicted (best model)
best_model = reg_models['Gradient Boosting']
y_pred = best_model.predict(X_test_scaled)
axes[1].scatter(y_test, y_pred, alpha=0.3, s=10)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[1].set_title('Actual vs Predicted (Gradient Boosting)')
axes[1].set_xlabel('Actual Price')
axes[1].set_ylabel('Predicted Price')

plt.tight_layout()
plt.savefig('regression_results.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- HYPERPARAMETER TUNING with GridSearchCV ---

print("\n" + "="*50)
print("HYPERPARAMETER TUNING - GridSearchCV")
print("="*50)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2]
}

grid_search = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train_scaled, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")
print(f"Test Score: {grid_search.score(X_test_scaled, y_test):.4f}")
```

```python
# --- ROC Curve & Precision-Recall (Classification Evaluation) ---
from sklearn.datasets import make_classification

# Generate a classification dataset
X_clf, y_clf = make_classification(n_samples=1000, n_features=20,
                                     n_informative=10, random_state=42)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42)

clf_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM': SVC(probability=True, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for name, model in clf_models.items():
    model.fit(X_train_c, y_train_c)
    y_prob = model.predict_proba(X_test_c)[:, 1]

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test_c, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})')

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test_c, y_prob)
    axes[1].plot(recall, precision, label=name)

axes[0].plot([0, 1], [0, 1], 'k--')
axes[0].set_title('ROC Curves')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_title('Precision-Recall Curves')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('classification_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## Hour 11-12: Unsupervised Learning & Feature Engineering

> *Sometimes you don't have labels. That's when clustering, dimensionality reduction, and anomaly detection shine.*

### Learning Objectives
- [ ] K-Means clustering, DBSCAN, hierarchical clustering
- [ ] PCA (Principal Component Analysis) for dimensionality reduction
- [ ] Feature engineering best practices
- [ ] Handling imbalanced datasets

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **StatQuest: K-Means Clustering** | YouTube | 15 min | [Watch](https://www.youtube.com/watch?v=4b5d3muPQmA) |
| **StatQuest: PCA** | YouTube | 20 min | [Watch](https://www.youtube.com/watch?v=FgakZw6K1QQ) |
| **Kaggle: Feature Engineering Course** | Kaggle Learn | 5 hrs | [Start](https://www.kaggle.com/learn/feature-engineering) |
| **Kaggle: Customer Segmentation Dataset** | Kaggle | 1 hr | [Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorials-in-python) |

### Hands-On Code: Unsupervised Learning

```python
# =============================================================
# HOUR 11-12: UNSUPERVISED LEARNING & FEATURE ENGINEERING
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs, load_digits

# --- K-MEANS CLUSTERING ---
# Generate clustered data
X_blobs, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)

# Find optimal k using Elbow Method
inertias = []
K_range = range(1, 10)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_blobs)
    inertias.append(km.inertia_)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Elbow plot
axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_title('Elbow Method for Optimal K')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia')
axes[0].axvline(x=4, color='r', linestyle='--', label='Optimal K=4')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Actual clusters
axes[1].scatter(X_blobs[:, 0], X_blobs[:, 1], c=y_true, cmap='viridis', s=30)
axes[1].set_title('Actual Clusters')

# K-Means predicted clusters
km = KMeans(n_clusters=4, random_state=42, n_init=10)
y_pred = km.fit_predict(X_blobs)
axes[2].scatter(X_blobs[:, 0], X_blobs[:, 1], c=y_pred, cmap='viridis', s=30)
axes[2].scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
               c='red', marker='X', s=200, edgecolors='black', linewidths=2)
axes[2].set_title('K-Means Predicted Clusters')

plt.tight_layout()
plt.savefig('clustering.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- PCA: Dimensionality Reduction ---
# Load handwritten digits (64 features -> visualize in 2D!)
digits = load_digits()
X_digits = digits.data
y_digits = digits.target

print(f"Digits dataset: {X_digits.shape[0]} samples, {X_digits.shape[1]} features")
print(f"Labels: {np.unique(y_digits)}")

# Apply PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_digits)

pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)

# Also check explained variance
pca_full = PCA()
pca_full.fit(X_scaled)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# PCA 2D projection
scatter = axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y_digits, cmap='tab10',
                          s=10, alpha=0.6)
axes[0].set_title('PCA: 64D -> 2D (Handwritten Digits)')
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.colorbar(scatter, ax=axes[0])

# Cumulative explained variance
axes[1].plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'b-')
axes[1].axhline(y=0.95, color='r', linestyle='--', label='95% variance')
n_95 = np.argmax(cumulative_variance >= 0.95) + 1
axes[1].axvline(x=n_95, color='g', linestyle='--', label=f'{n_95} components')
axes[1].set_title('Cumulative Explained Variance')
axes[1].set_xlabel('Number of Components')
axes[1].set_ylabel('Cumulative Explained Variance')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('pca_visualization.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n95% of variance explained by {n_95} out of 64 components!")
```

```python
# --- FEATURE ENGINEERING TOOLKIT ---

def engineer_features(df):
    """A reusable feature engineering pipeline"""
    df = df.copy()

    # 1. Handle missing values
    numeric_cols = df.select_dtypes(include='number').columns
    categorical_cols = df.select_dtypes(include='object').columns

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)

    # 2. Create interaction features
    if len(numeric_cols) >= 2:
        for i in range(min(3, len(numeric_cols))):
            for j in range(i+1, min(4, len(numeric_cols))):
                col1, col2 = numeric_cols[i], numeric_cols[j]
                df[f'{col1}_x_{col2}'] = df[col1] * df[col2]

    # 3. Binning continuous features
    for col in numeric_cols[:3]:
        df[f'{col}_binned'] = pd.qcut(df[col], q=5, labels=False, duplicates='drop')

    # 4. Log transform skewed features
    for col in numeric_cols:
        if df[col].min() > 0 and df[col].skew() > 1:
            df[f'{col}_log'] = np.log1p(df[col])

    return df

# Demo with a real dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df_engineered = engineer_features(df)
print(f"Original features: {df.shape[1]}")
print(f"Engineered features: {df_engineered.shape[1]}")
print(f"New columns: {set(df_engineered.columns) - set(df.columns)}")
```

---

# PHASE 3: DEEP LEARNING (Hours 13-18)

---

## Hour 13-14: Neural Networks from Scratch + TensorFlow/Keras

> *A neural network is just matrix multiplication + activation functions. Once you see that, the magic becomes engineering.*

### Learning Objectives
- [ ] Build a neural network from scratch (NumPy only)
- [ ] Understand backpropagation intuitively
- [ ] Build with TensorFlow/Keras
- [ ] Train on real datasets

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **3Blue1Brown: Neural Networks** | YouTube | 1 hr | [Watch Playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) |
| **TensorFlow Official Tutorials** | TensorFlow | 2 hrs | [Start](https://www.tensorflow.org/tutorials) |
| **Keras Getting Started** | Keras | 1 hr | [Start](https://keras.io/getting_started/) |
| **Kaggle: Intro to Deep Learning** | Kaggle Learn | 4 hrs | [Start Course](https://www.kaggle.com/learn/intro-to-deep-learning) |
| **Neural Network Playground** | TensorFlow | 30 min | [Play](https://playground.tensorflow.org/) |
| **Andrej Karpathy: Zero to Hero** | YouTube | 25 hrs | [Watch Playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) |
| **fast.ai: Deep Learning Part 1** | fast.ai | Full course | [Start](https://course.fast.ai/) |
| **MIT Intro to Deep Learning (6.S191)** | MIT | Full course | [Watch](http://introtodeeplearning.com/) |
| **Neural Networks & DL (Free Book)** | Michael Nielsen | 15-20 hrs | [Read](http://neuralnetworksanddeeplearning.com/) |

### Hands-On Code: Neural Network from Scratch

```python
# =============================================================
# HOUR 13-14: NEURAL NETWORKS - From Scratch, Then Keras
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

import numpy as np
import matplotlib.pyplot as plt

# --- PART 1: Neural Network FROM SCRATCH (Pure NumPy) ---

class NeuralNetworkFromScratch:
    """A simple 2-layer neural network built with only NumPy"""

    def __init__(self, input_size, hidden_size, output_size):
        # Initialize weights randomly (Xavier initialization)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def backward(self, X, y, learning_rate=0.01):
        m = X.shape[0]

        # Output layer gradient
        dz2 = self.a2 - y.reshape(-1, 1)
        dW2 = (self.a1.T @ dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        # Hidden layer gradient (backpropagation!)
        dz1 = (dz2 @ self.W2.T) * self.relu_derivative(self.z1)
        dW1 = (X.T @ dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        # Update weights (gradient descent!)
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def compute_loss(self, y_true, y_pred):
        m = len(y_true)
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        loss = -np.mean(y_true.reshape(-1, 1) * np.log(y_pred) +
                       (1 - y_true.reshape(-1, 1)) * np.log(1 - y_pred))
        return loss

    def train(self, X, y, epochs=1000, learning_rate=0.1):
        losses = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y, y_pred)
            self.backward(X, y, learning_rate)
            losses.append(loss)
            if epoch % 100 == 0:
                acc = np.mean((y_pred > 0.5).flatten() == y)
                print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | Accuracy: {acc:.4f}")
        return losses

# Create XOR dataset (can't be solved by single neuron!)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])  # XOR

print("Training Neural Network FROM SCRATCH on XOR problem...")
print("(XOR requires a hidden layer - single neurons can't solve it!)\n")

nn = NeuralNetworkFromScratch(input_size=2, hidden_size=8, output_size=1)
losses = nn.train(X, y, epochs=1000, learning_rate=1.0)

# Test
predictions = nn.forward(X)
print(f"\nResults:")
for i in range(len(X)):
    print(f"  Input: {X[i]} | Predicted: {predictions[i][0]:.4f} | Actual: {y[i]}")

# Plot loss
plt.figure(figsize=(10, 4))
plt.plot(losses)
plt.title('Neural Network Training Loss (From Scratch!)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)
plt.savefig('nn_from_scratch.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- PART 2: TensorFlow/Keras (The Industry Standard) ---
# In Colab, TensorFlow is pre-installed!

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print(f"TensorFlow version: {tf.__version__}")

# Load a real dataset
digits = load_digits()
X = digits.data
y = digits.target

# Preprocess
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print(f"Training: {X_train.shape}, Test: {X_test.shape}")
print(f"Classes: {len(np.unique(y))} (digits 0-9)")
```

```python
# --- Build a Neural Network with Keras ---

model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(64,)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```

```python
# --- Train the model ---

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f}")

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history.history['accuracy'], label='Train')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history.history['loss'], label='Train')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('keras_training.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- Visualize Predictions ---

predictions = model.predict(X_test[:25])
predicted_labels = np.argmax(predictions, axis=1)

fig, axes = plt.subplots(5, 5, figsize=(12, 12))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i].reshape(8, 8), cmap='gray')
    color = 'green' if predicted_labels[i] == y_test[i] else 'red'
    ax.set_title(f'Pred: {predicted_labels[i]} | True: {y_test[i]}',
                 color=color, fontsize=10)
    ax.axis('off')

plt.suptitle('Neural Network Predictions on Handwritten Digits', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('digit_predictions.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## Hour 15-16: Computer Vision with CNNs

> *Convolutional Neural Networks gave machines the ability to see. Now you'll build one.*

### Learning Objectives
- [ ] How convolutions work (filters, feature maps)
- [ ] Build a CNN for image classification
- [ ] Transfer learning (use pre-trained models)
- [ ] Data augmentation

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **Kaggle: Computer Vision Course** | Kaggle Learn | 4 hrs | [Start Course](https://www.kaggle.com/learn/computer-vision) |
| **CNN Explainer (Interactive)** | Georgia Tech | 30 min | [Explore](https://poloclub.github.io/cnn-explainer/) |
| **TensorFlow CNN Tutorial** | TensorFlow | 1 hr | [Start](https://www.tensorflow.org/tutorials/images/cnn) |
| **Kaggle: Dogs vs Cats** | Kaggle | 2 hrs | [Competition](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition) |
| **Transfer Learning Guide** | TensorFlow | 1 hr | [Read](https://www.tensorflow.org/tutorials/images/transfer_learning) |
| **CS231n: CNNs for Visual Recognition** | Stanford (Free) | Full course | [Start](http://cs231n.stanford.edu/) |

### Hands-On Code: Building a CNN

```python
# =============================================================
# HOUR 15-16: COMPUTER VISION WITH CNNs
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt

# Load CIFAR-10 dataset (60,000 32x32 color images, 10 classes)
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Normalize pixel values to 0-1
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

print(f"Training: {X_train.shape}")
print(f"Test: {X_test.shape}")
print(f"Classes: {class_names}")

# Show sample images
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i])
    ax.set_title(class_names[y_train[i][0]])
    ax.axis('off')
plt.suptitle('CIFAR-10 Sample Images', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

```python
# --- Build a CNN from Scratch ---

cnn_model = models.Sequential([
    # Block 1: Convolution + Pooling
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 2: Deeper features
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 3: Even deeper
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Classification head
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

cnn_model.summary()
print(f"\nTotal parameters: {cnn_model.count_params():,}")
```

```python
# --- Train the CNN ---

# Data augmentation (crucial for good performance!)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

history = cnn_model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

test_loss, test_accuracy = cnn_model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f}")
```

```python
# --- Transfer Learning (Using Pre-trained Models) ---

# This is how AI engineers work in production - don't train from scratch!
from tensorflow.keras.applications import MobileNetV2

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(32, 32, 3))
base_model.trainable = False  # Freeze pre-trained weights

transfer_model = models.Sequential([
    # Resize images for MobileNetV2
    layers.Resizing(96, 96),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

transfer_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train only the top layers (transfer learning!)
transfer_history = transfer_model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

transfer_loss, transfer_acc = transfer_model.evaluate(X_test, y_test, verbose=0)
print(f"\nTransfer Learning Test Accuracy: {transfer_acc:.4f}")
print(f"Custom CNN Test Accuracy: {test_accuracy:.4f}")
```

```python
# --- Visualize CNN Feature Maps ---

# See what the CNN "sees"!
feature_model = models.Model(
    inputs=cnn_model.input,
    outputs=[layer.output for layer in cnn_model.layers if 'conv' in layer.name][:4]
)

test_image = X_test[0:1]
feature_maps = feature_model.predict(test_image)

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
fig.suptitle('What the CNN Sees (Feature Maps)', fontsize=14, fontweight='bold')

for i in range(min(8, feature_maps[0].shape[-1])):
    axes[0, i].imshow(feature_maps[0][0, :, :, i], cmap='viridis')
    axes[0, i].axis('off')
    axes[0, i].set_title(f'Layer 1, Filter {i}', fontsize=8)

for i in range(min(8, feature_maps[1].shape[-1])):
    axes[1, i].imshow(feature_maps[1][0, :, :, i], cmap='viridis')
    axes[1, i].axis('off')
    axes[1, i].set_title(f'Layer 2, Filter {i}', fontsize=8)

plt.tight_layout()
plt.savefig('cnn_features.png', dpi=150, bbox_inches='tight')
plt.show()
```

### Kaggle Competition
> Try the [Dogs vs Cats](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition) competition using transfer learning!

---

## Hour 17-18: Natural Language Processing (Without LLMs)

> *Before GPT, there was TF-IDF, Word2Vec, and LSTMs. These still power most production NLP systems.*

### Learning Objectives
- [ ] Text preprocessing (tokenization, stemming, lemmatization)
- [ ] Bag of Words, TF-IDF
- [ ] Word embeddings (Word2Vec)
- [ ] Sentiment analysis, text classification
- [ ] Sequence models (RNN/LSTM) for text

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **Kaggle: Natural Language Processing** | Kaggle Learn | 4 hrs | [Start Course](https://www.kaggle.com/learn/natural-language-processing) |
| **The Illustrated Transformer** | Jay Alammar (Blog) | 1-2 hrs | [Read](https://jalammar.github.io/illustrated-transformer/) |
| **The Illustrated BERT** | Jay Alammar (Blog) | 1-2 hrs | [Read](https://jalammar.github.io/illustrated-bert/) |
| **The Annotated Transformer** | Harvard NLP | 3-5 hrs | [Read](https://nlp.seas.harvard.edu/annotated-transformer/) |
| **NLTK Book (Free)** | NLTK.org | Reference | [Read](https://www.nltk.org/book/) |
| **spaCy 101** | spaCy Docs | 30 min | [Read](https://spacy.io/usage/spacy-101) |
| **Kaggle: Disaster Tweets** | Kaggle | 2 hrs | [Competition](https://www.kaggle.com/competitions/nlp-getting-started) |
| **Stanford CS224n: NLP** | Stanford (Free) | Full course | [Watch](http://web.stanford.edu/class/cs224n/) |

### Hands-On Code: NLP Pipeline

```python
# =============================================================
# HOUR 17-18: NLP WITHOUT LLMs
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# Install dependencies in Colab
!pip install nltk wordcloud -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from wordcloud import WordCloud

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print("NLP Tools Ready!")
```

```python
# --- STEP 1: Text Preprocessing Pipeline ---

class TextPreprocessor:
    """A reusable NLP preprocessing pipeline"""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize(self, text):
        return word_tokenize(text)

    def remove_stopwords(self, tokens):
        return [t for t in tokens if t not in self.stop_words and len(t) > 2]

    def lemmatize(self, tokens):
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def preprocess(self, text):
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)
        return ' '.join(tokens)

# Test it
preprocessor = TextPreprocessor()
sample_texts = [
    "I absolutely LOVED this movie! The acting was amazing! 5/5 stars!!!",
    "This was the worst film I've ever seen. Terrible acting, boring plot.",
    "The movie was okay, nothing special. Had some good moments though.",
    "OMG!! Best movie EVER!! I cried at the ending! <3 <3 http://review.com"
]

for text in sample_texts:
    print(f"Original:    {text[:60]}...")
    print(f"Preprocessed: {preprocessor.preprocess(text)}\n")
```

```python
# --- STEP 2: Real Sentiment Analysis on Movie Reviews ---
# Using the classic IMDB dataset

# Load a movie review dataset
from sklearn.datasets import fetch_20newsgroups

# Let's use a text classification dataset
categories = ['rec.sport.baseball', 'sci.space', 'comp.graphics', 'talk.politics.guns']
newsgroups = fetch_20newsgroups(subset='all', categories=categories, random_state=42)

texts = newsgroups.data
labels = newsgroups.target
label_names = newsgroups.target_names

print(f"Dataset: {len(texts)} documents, {len(label_names)} categories")
print(f"Categories: {label_names}")

# Preprocess all texts
print("\nPreprocessing texts...")
processed_texts = [preprocessor.preprocess(text) for text in texts]
```

```python
# --- STEP 3: TF-IDF Vectorization ---

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X = tfidf.fit_transform(processed_texts)
y = labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Vocabulary size: {len(tfidf.vocabulary_)}")
print(f"Feature matrix shape: {X.shape}")

# Train multiple classifiers
nlp_models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

for name, model in nlp_models.items():
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    print(f"{name:25s} | Accuracy: {accuracy:.4f}")

# Best model detailed report
best_model = nlp_models['Logistic Regression']
y_pred = best_model.predict(X_test)
print(f"\nDetailed Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=label_names))
```

```python
# --- STEP 4: Visualize NLP Results ---

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Word Cloud per category
for idx, (ax, category) in enumerate(zip(axes[:3], label_names[:3])):
    cat_texts = ' '.join([processed_texts[i] for i in range(len(labels)) if labels[i] == idx])
    wordcloud = WordCloud(width=400, height=300, background_color='white',
                          max_words=50, colormap='viridis').generate(cat_texts)
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.set_title(category, fontsize=12, fontweight='bold')
    ax.axis('off')

plt.suptitle('Word Clouds by Category', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('nlp_wordclouds.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- STEP 5: Simple Sentiment Classifier You Can Use ---

def predict_category(text, model, vectorizer, label_names):
    """Predict the category of any text"""
    processed = preprocessor.preprocess(text)
    features = vectorizer.transform([processed])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    return {
        'text': text[:80] + '...',
        'predicted': label_names[prediction],
        'confidence': probabilities[prediction],
        'all_probs': {name: f"{prob:.2%}" for name, prob in zip(label_names, probabilities)}
    }

# Test with new texts
test_texts = [
    "The Yankees scored 5 runs in the bottom of the 9th inning",
    "NASA launched a new satellite to study Mars atmosphere",
    "The new GPU renders 3D graphics at 120 frames per second",
    "The constitutional right to bear arms is debated in congress"
]

print("="*60)
print("TEXT CLASSIFICATION PREDICTIONS")
print("="*60)
for text in test_texts:
    result = predict_category(text, best_model, tfidf, label_names)
    print(f"\nText: {result['text']}")
    print(f"Predicted: {result['predicted']} (confidence: {result['confidence']:.2%})")
```

### Kaggle Competition
> Try the [NLP Getting Started: Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) competition!

---

# PHASE 4: REAL-WORLD AI ENGINEERING (Hours 19-24)

---

## Hour 19-20: Time Series, Recommenders & Anomaly Detection

> *These three domains represent the bread-and-butter of AI engineering jobs that don't involve LLMs.*

### Learning Objectives
- [ ] Time series forecasting (ARIMA, Prophet)
- [ ] Recommendation systems (collaborative filtering)
- [ ] Anomaly detection (isolation forest, autoencoders)
- [ ] Real-world applications and datasets

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **Kaggle: Time Series Course** | Kaggle Learn | 5 hrs | [Start Course](https://www.kaggle.com/learn/time-series) |
| **Facebook Prophet Quickstart** | Prophet Docs | 30 min | [Read](https://facebook.github.io/prophet/docs/quick_start.html) |
| **Building Recommender Systems** | Google Developers | 1 hr | [Read](https://developers.google.com/machine-learning/recommendation) |
| **Kaggle: Store Sales Forecasting** | Kaggle | 2 hrs | [Competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) |

### Hands-On Code: Three Real-World AI Systems

```python
# =============================================================
# HOUR 19-20: TIME SERIES, RECOMMENDERS, ANOMALY DETECTION
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# --- PART 1: TIME SERIES FORECASTING ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Generate realistic time series data (stock-like)
np.random.seed(42)
dates = pd.date_range('2020-01-01', periods=500, freq='D')
trend = np.linspace(100, 150, 500)
seasonal = 10 * np.sin(2 * np.pi * np.arange(500) / 365)
noise = np.random.randn(500) * 3
price = trend + seasonal + noise

ts_df = pd.DataFrame({'date': dates, 'price': price})
ts_df.set_index('date', inplace=True)

# Moving averages (simple but powerful!)
ts_df['MA_7'] = ts_df['price'].rolling(window=7).mean()
ts_df['MA_30'] = ts_df['price'].rolling(window=30).mean()

# Simple forecasting: train/test split for time series
train_size = int(len(ts_df) * 0.8)
train = ts_df[:train_size]
test = ts_df[train_size:]

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train.index, train['price'], label='Training Data', alpha=0.7)
ax.plot(test.index, test['price'], label='Test Data', alpha=0.7)
ax.plot(ts_df.index, ts_df['MA_7'], label='7-day MA', linewidth=2)
ax.plot(ts_df.index, ts_df['MA_30'], label='30-day MA', linewidth=2)
ax.axvline(x=train.index[-1], color='r', linestyle='--', label='Train/Test Split')
ax.set_title('Time Series Forecasting', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('time_series.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- LSTM for Time Series (Deep Learning approach) ---
import tensorflow as tf
from tensorflow.keras import layers, models

def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

# Prepare data for LSTM
scaler = MinMaxScaler()
scaled_price = scaler.fit_transform(ts_df['price'].values.reshape(-1, 1))

SEQ_LENGTH = 30
X_seq, y_seq = create_sequences(scaled_price, SEQ_LENGTH)
split = int(len(X_seq) * 0.8)
X_train_ts, X_test_ts = X_seq[:split], X_seq[split:]
y_train_ts, y_test_ts = y_seq[:split], y_seq[split:]

# Build LSTM model
lstm_model = models.Sequential([
    layers.LSTM(64, return_sequences=True, input_shape=(SEQ_LENGTH, 1)),
    layers.Dropout(0.2),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(1)
])

lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_train_ts, y_train_ts, epochs=20, batch_size=32, validation_split=0.1, verbose=1)

# Predict
predictions = lstm_model.predict(X_test_ts)
predictions = scaler.inverse_transform(predictions)
actual = scaler.inverse_transform(y_test_ts)

print(f"LSTM MAE: {np.mean(np.abs(predictions - actual)):.2f}")
```

```python
# --- PART 2: RECOMMENDATION SYSTEM ---

# Simple Collaborative Filtering
from sklearn.metrics.pairwise import cosine_similarity

# Create a user-item rating matrix (movie ratings)
np.random.seed(42)
n_users, n_movies = 50, 20
movie_names = [f"Movie_{i}" for i in range(n_movies)]

# Sparse ratings (most users haven't rated most movies)
ratings = np.zeros((n_users, n_movies))
for i in range(n_users):
    n_rated = np.random.randint(3, 10)
    rated_movies = np.random.choice(n_movies, n_rated, replace=False)
    ratings[i, rated_movies] = np.random.randint(1, 6, n_rated)

ratings_df = pd.DataFrame(ratings, columns=movie_names)
print("User-Item Rating Matrix (sample):")
print(ratings_df.head(10).to_string())

# User-based collaborative filtering
user_similarity = cosine_similarity(ratings)
print(f"\nUser similarity matrix shape: {user_similarity.shape}")

def recommend_movies(user_id, ratings, similarity, n_recommendations=5):
    user_ratings = ratings[user_id]
    unrated = np.where(user_ratings == 0)[0]

    # Weighted average of similar users' ratings
    predictions = {}
    for movie_idx in unrated:
        rated_users = np.where(ratings[:, movie_idx] > 0)[0]
        if len(rated_users) == 0:
            continue
        sim_scores = similarity[user_id, rated_users]
        weighted_ratings = np.dot(sim_scores, ratings[rated_users, movie_idx])
        if np.sum(np.abs(sim_scores)) > 0:
            predictions[movie_idx] = weighted_ratings / np.sum(np.abs(sim_scores))

    top_movies = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
    return [(movie_names[idx], f"{score:.2f}") for idx, score in top_movies]

print(f"\nRecommendations for User 0:")
recs = recommend_movies(0, ratings, user_similarity)
for movie, score in recs:
    print(f"  {movie}: predicted rating {score}")
```

```python
# --- PART 3: ANOMALY DETECTION ---

from sklearn.ensemble import IsolationForest

# Generate normal + anomalous data
np.random.seed(42)
normal_data = np.random.randn(1000, 2) * 2 + 5
anomalies = np.random.uniform(low=-5, high=15, size=(50, 2))
data = np.vstack([normal_data, anomalies])
true_labels = np.array([1] * 1000 + [-1] * 50)

# Isolation Forest
iso_forest = IsolationForest(contamination=0.05, random_state=42)
predictions = iso_forest.fit_predict(data)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Actual anomalies
axes[0].scatter(data[true_labels == 1, 0], data[true_labels == 1, 1],
               c='blue', s=10, alpha=0.5, label='Normal')
axes[0].scatter(data[true_labels == -1, 0], data[true_labels == -1, 1],
               c='red', s=50, marker='x', label='Anomaly')
axes[0].set_title('Actual Labels')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Detected anomalies
axes[1].scatter(data[predictions == 1, 0], data[predictions == 1, 1],
               c='blue', s=10, alpha=0.5, label='Normal')
axes[1].scatter(data[predictions == -1, 0], data[predictions == -1, 1],
               c='red', s=50, marker='x', label='Detected Anomaly')
axes[1].set_title('Isolation Forest Detection')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('Anomaly Detection with Isolation Forest', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('anomaly_detection.png', dpi=150, bbox_inches='tight')
plt.show()

# Accuracy
from sklearn.metrics import classification_report
print(classification_report(true_labels, predictions, target_names=['Anomaly', 'Normal']))
```

---

## Hour 21-22: Model Deployment & MLOps

> *A model that sits in a notebook is a toy. A model behind an API is a product. This is where engineering meets AI.*

### Learning Objectives
- [ ] Save and load models (pickle, joblib, SavedModel)
- [ ] Build a REST API with FastAPI/Flask
- [ ] Containerize with Docker
- [ ] MLOps basics: experiment tracking, model registry

### Resources

| Resource | Platform | Time | Link |
|----------|----------|------|------|
| **FastAPI Tutorial** | FastAPI Docs | 1 hr | [Start](https://fastapi.tiangolo.com/tutorial/) |
| **Flask for ML Deployment** | YouTube (Krish Naik) | 1 hr | [Watch](https://www.youtube.com/watch?v=mrExsjcvF4o) |
| **MLflow Quickstart** | MLflow Docs | 30 min | [Start](https://mlflow.org/docs/latest/quickstarts/mlflow-tracing-quickstart.html) |
| **Docker for Data Science** | Towards Data Science | 30 min | [Read](https://towardsdatascience.com/docker-for-data-science-a-step-by-step-guide-1e5f7f3baf8e/) |
| **Made With ML: MLOps** | Made With ML | 3 hrs | [Start](https://madewithml.com/) |
| **Full Stack Deep Learning** | FSDL | Full course | [Start](https://fullstackdeeplearning.com/) |
| **Google Vertex AI** | Google Cloud | 2 hrs | [Start](https://cloud.google.com/vertex-ai/docs) |

### Hands-On Code: Deploy Your Model

```python
# =============================================================
# HOUR 21-22: MODEL DEPLOYMENT & MLOps
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# --- STEP 1: Train & Save a Production Model ---
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
import pickle
import json

# Train on Titanic (our running example)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Preprocessing pipeline
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
df['Embarked'] = LabelEncoder().fit_transform(df['Embarked'])

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
X = df[features]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_train_scaled, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
print(f"Model accuracy: {accuracy:.4f}")

# Save model and scaler
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))

# Save model metadata
metadata = {
    "model_name": "titanic_survival_predictor",
    "model_type": "GradientBoostingClassifier",
    "features": features,
    "accuracy": float(accuracy),
    "version": "1.0.0"
}
json.dump(metadata, open('model_metadata.json', 'w'), indent=2)

print("Model saved! Files: model.pkl, scaler.pkl, model_metadata.json")
```

```python
# --- STEP 2: Build a Prediction API (FastAPI) ---

# In Colab, we'll create the API file and test it locally

api_code = '''
# app.py - FastAPI ML Prediction API
# Run with: uvicorn app:app --reload

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import json

app = FastAPI(title="Titanic Survival Predictor API", version="1.0.0")

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
metadata = json.load(open("model_metadata.json", "r"))

class PassengerInput(BaseModel):
    Pclass: int        # 1, 2, or 3
    Sex: int           # 0=female, 1=male
    Age: float         # age in years
    SibSp: int         # siblings/spouses aboard
    Parch: int         # parents/children aboard
    Fare: float        # ticket fare
    Embarked: int      # 0=C, 1=Q, 2=S

class PredictionOutput(BaseModel):
    survived: bool
    survival_probability: float
    confidence: str

@app.get("/")
def root():
    return {"message": "Titanic Survival Predictor API", "version": metadata["version"]}

@app.get("/health")
def health():
    return {"status": "healthy", "model_accuracy": metadata["accuracy"]}

@app.post("/predict", response_model=PredictionOutput)
def predict(passenger: PassengerInput):
    features = np.array([[
        passenger.Pclass, passenger.Sex, passenger.Age,
        passenger.SibSp, passenger.Parch, passenger.Fare, passenger.Embarked
    ]])

    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]

    survival_prob = probability[1]
    confidence = "high" if max(probability) > 0.8 else "medium" if max(probability) > 0.6 else "low"

    return PredictionOutput(
        survived=bool(prediction),
        survival_probability=round(float(survival_prob), 4),
        confidence=confidence
    )
'''

with open('app.py', 'w') as f:
    f.write(api_code)

print("API file created: app.py")
print("\\nTo run locally:")
print("  pip install fastapi uvicorn")
print("  uvicorn app:app --reload")
print("  Visit: http://localhost:8000/docs")
```

```python
# --- STEP 3: Experiment Tracking with MLflow ---

!pip install mlflow -q

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

mlflow.set_experiment("titanic-survival")

experiments = [
    {"name": "LogisticRegression", "model": LogisticRegression(max_iter=1000)},
    {"name": "RandomForest_100", "model": RandomForestClassifier(n_estimators=100, random_state=42)},
    {"name": "RandomForest_200", "model": RandomForestClassifier(n_estimators=200, random_state=42)},
    {"name": "GradientBoosting", "model": GradientBoostingClassifier(n_estimators=200, random_state=42)},
]

for exp in experiments:
    with mlflow.start_run(run_name=exp["name"]):
        model = exp["model"]
        model.fit(X_train_scaled, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test_scaled))

        mlflow.log_param("model_type", exp["name"])
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")

        print(f"{exp['name']:30s} | Accuracy: {accuracy:.4f}")

print("\nMLflow tracking complete! Run 'mlflow ui' to visualize experiments.")
```

```python
# --- STEP 4: Dockerfile for Deployment ---

dockerfile = '''
# Dockerfile for ML Model Deployment
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model.pkl scaler.pkl model_metadata.json app.py ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
'''

requirements = '''
fastapi==0.104.1
uvicorn==0.24.0
scikit-learn==1.3.2
numpy==1.26.2
pydantic==2.5.2
'''

with open('Dockerfile', 'w') as f:
    f.write(dockerfile)
with open('requirements.txt', 'w') as f:
    f.write(requirements)

print("Deployment files created!")
print("\\nTo deploy:")
print("  docker build -t titanic-predictor .")
print("  docker run -p 8000:8000 titanic-predictor")
print("  Visit: http://localhost:8000/docs")
```

---

## Hour 23-24: Capstone Project & Portfolio

> *Your final 2 hours. Build something real. Ship it. Add it to your portfolio.*

### Learning Objectives
- [ ] Complete an end-to-end ML project
- [ ] Build a portfolio README
- [ ] Know what to learn next
- [ ] Understand the AI Engineer job market

### Capstone Project: End-to-End ML Pipeline

```python
# =============================================================
# HOUR 23-24: CAPSTONE - Complete ML Project
# Guided by Loaii Abdalslam | LAP-laybook
# =============================================================

# PROJECT: Credit Card Fraud Detection System
# (A real, production-relevant AI engineering project)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, precision_recall_curve, f1_score)
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("CAPSTONE PROJECT: Credit Card Fraud Detection")
print("="*60)

# Generate realistic fraud dataset
# (In real life, use kaggle.com/datasets/mlg-ulb/creditcardfraud)
np.random.seed(42)
n_legit = 9500
n_fraud = 500

# Legitimate transactions
legit_amount = np.random.exponential(50, n_legit)
legit_features = np.random.randn(n_legit, 10)

# Fraudulent transactions (different patterns)
fraud_amount = np.random.exponential(200, n_fraud)
fraud_features = np.random.randn(n_fraud, 10) + 0.5  # Shifted distribution

# Combine
amounts = np.concatenate([legit_amount, fraud_amount])
features = np.vstack([legit_features, fraud_features])
labels = np.array([0] * n_legit + [1] * n_fraud)

# Create DataFrame
feature_names = [f'V{i}' for i in range(1, 11)]
df = pd.DataFrame(features, columns=feature_names)
df['Amount'] = amounts
df['Class'] = labels

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nDataset shape: {df.shape}")
print(f"Fraud ratio: {df['Class'].mean():.2%}")
print(f"\nClass distribution:\n{df['Class'].value_counts()}")
```

```python
# --- STEP 1: Exploratory Data Analysis ---

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Credit Card Fraud Detection - EDA', fontsize=16, fontweight='bold')

# Amount distribution by class
axes[0, 0].hist(df[df['Class']==0]['Amount'], bins=50, alpha=0.5, label='Legit', color='blue')
axes[0, 0].hist(df[df['Class']==1]['Amount'], bins=50, alpha=0.5, label='Fraud', color='red')
axes[0, 0].set_title('Transaction Amount Distribution')
axes[0, 0].legend()
axes[0, 0].set_xlabel('Amount')

# Class imbalance
df['Class'].value_counts().plot(kind='bar', ax=axes[0, 1], color=['steelblue', 'coral'])
axes[0, 1].set_title('Class Distribution (Imbalanced!)')
axes[0, 1].set_xticklabels(['Legitimate', 'Fraud'], rotation=0)

# Correlation heatmap
corr = df.corr()
sns.heatmap(corr, cmap='coolwarm', center=0, ax=axes[1, 0], fmt='.1f',
            xticklabels=True, yticklabels=True, annot=False)
axes[1, 0].set_title('Feature Correlation')

# Feature importance preview
axes[1, 1].barh(feature_names + ['Amount'],
                np.abs(corr['Class'][:-1]).values,
                color='teal')
axes[1, 1].set_title('Feature Correlation with Fraud')
axes[1, 1].set_xlabel('|Correlation|')

plt.tight_layout()
plt.savefig('capstone_eda.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# --- STEP 2: Feature Engineering & Preprocessing ---

# Scale amount
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))

# Prepare features
feature_cols = feature_names + ['Amount_scaled']
X = df[feature_cols]
y = df['Class']

# Stratified split (preserves fraud ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training: {X_train.shape[0]} samples (fraud: {y_train.mean():.2%})")
print(f"Test: {X_test.shape[0]} samples (fraud: {y_test.mean():.2%})")

# Compute class weights (handle imbalance)
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weight_dict = dict(zip(np.unique(y_train), class_weights))
print(f"Class weights: {weight_dict}")
```

```python
# --- STEP 3: Train Multiple Models ---

models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42)
}

results = {}
for name, model in models.items():
    # Train with cross-validation
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_prob)
    }

    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(f"F1 Score: {results[name]['f1']:.4f}")
    print(f"ROC AUC: {results[name]['auc']:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
```

```python
# --- STEP 4: Advanced Visualization ---

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Fraud Detection Model Evaluation', fontsize=16, fontweight='bold')

# ROC Curves
from sklearn.metrics import roc_curve
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes[0, 0].plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
axes[0, 0].plot([0, 1], [0, 1], 'k--')
axes[0, 0].set_title('ROC Curves')
axes[0, 0].set_xlabel('False Positive Rate')
axes[0, 0].set_ylabel('True Positive Rate')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Precision-Recall Curves
for name, res in results.items():
    precision, recall, _ = precision_recall_curve(y_test, res['y_prob'])
    axes[0, 1].plot(recall, precision, label=name)
axes[0, 1].set_title('Precision-Recall Curves')
axes[0, 1].set_xlabel('Recall')
axes[0, 1].set_ylabel('Precision')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Best model confusion matrix
best_name = max(results, key=lambda x: results[x]['f1'])
cm = confusion_matrix(y_test, results[best_name]['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
            xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
axes[1, 0].set_title(f'Confusion Matrix ({best_name})')
axes[1, 0].set_ylabel('Actual')
axes[1, 0].set_xlabel('Predicted')

# Model comparison
model_names = list(results.keys())
f1_scores = [results[n]['f1'] for n in model_names]
auc_scores = [results[n]['auc'] for n in model_names]

x = np.arange(len(model_names))
width = 0.35
axes[1, 1].bar(x - width/2, f1_scores, width, label='F1 Score', color='steelblue')
axes[1, 1].bar(x + width/2, auc_scores, width, label='ROC AUC', color='coral')
axes[1, 1].set_title('Model Comparison')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(model_names, rotation=15)
axes[1, 1].legend()
axes[1, 1].set_ylim(0.5, 1.0)

plt.tight_layout()
plt.savefig('capstone_results.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nBest Model: {best_name}")
print(f"F1 Score: {results[best_name]['f1']:.4f}")
print(f"ROC AUC: {results[best_name]['auc']:.4f}")
```

```python
# --- STEP 5: Save Everything for Production ---

import pickle
import json
from datetime import datetime

# Save best model
best_model = results[best_name]['model']
pickle.dump(best_model, open('fraud_detector_model.pkl', 'wb'))
pickle.dump(scaler, open('fraud_detector_scaler.pkl', 'wb'))

# Model card
model_card = {
    "model_name": "credit_card_fraud_detector",
    "version": "1.0.0",
    "date_trained": datetime.now().isoformat(),
    "model_type": best_name,
    "features": feature_cols,
    "metrics": {
        "f1_score": float(results[best_name]['f1']),
        "roc_auc": float(results[best_name]['auc'])
    },
    "dataset": {
        "total_samples": len(df),
        "fraud_ratio": float(df['Class'].mean()),
        "train_test_split": "80/20 stratified"
    },
    "author": "Loaii Abdalslam",
    "project": "LAP-laybook Capstone"
}

with open('model_card.json', 'w') as f:
    json.dump(model_card, f, indent=2)

print("Production files saved!")
print("  - fraud_detector_model.pkl")
print("  - fraud_detector_scaler.pkl")
print("  - model_card.json")
```

---

# Complete Resource Library

## Free Courses (Structured Learning)

| Course | Provider | Duration | Level | Link |
|--------|----------|----------|-------|------|
| **Python** | Kaggle Learn | 5 hrs | Beginner | [Start](https://www.kaggle.com/learn/python) |
| **Pandas** | Kaggle Learn | 4 hrs | Beginner | [Start](https://www.kaggle.com/learn/pandas) |
| **Data Visualization** | Kaggle Learn | 4 hrs | Beginner | [Start](https://www.kaggle.com/learn/data-visualization) |
| **Intro to Machine Learning** | Kaggle Learn | 3 hrs | Beginner | [Start](https://www.kaggle.com/learn/intro-to-machine-learning) |
| **Intermediate Machine Learning** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/intermediate-machine-learning) |
| **Feature Engineering** | Kaggle Learn | 5 hrs | Intermediate | [Start](https://www.kaggle.com/learn/feature-engineering) |
| **Intro to Deep Learning** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/intro-to-deep-learning) |
| **Computer Vision** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/computer-vision) |
| **NLP** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/natural-language-processing) |
| **Time Series** | Kaggle Learn | 5 hrs | Intermediate | [Start](https://www.kaggle.com/learn/time-series) |
| **Intro to AI Ethics** | Kaggle Learn | 4 hrs | Beginner | [Start](https://www.kaggle.com/learn/intro-to-ai-ethics) |
| **Intro to SQL** | Kaggle Learn | 3 hrs | Beginner | [Start](https://www.kaggle.com/learn/intro-to-sql) |
| **Advanced SQL** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/advanced-sql) |
| **Data Cleaning** | Kaggle Learn | 4 hrs | Beginner | [Start](https://www.kaggle.com/learn/data-cleaning) |
| **ML Explainability** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/machine-learning-explainability) |
| **Geospatial Analysis** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/geospatial-analysis) |
| **Intro to Game AI & RL** | Kaggle Learn | 4 hrs | Intermediate | [Start](https://www.kaggle.com/learn/intro-to-game-ai-and-reinforcement-learning) |
| **Machine Learning Crash Course** | Google | 15 hrs | Beginner | [Start](https://developers.google.com/machine-learning/crash-course) |
| **Practical Deep Learning** | fast.ai | 20 hrs | Intermediate | [Start](https://course.fast.ai/) |
| **MIT Intro to Deep Learning** | MIT | 20 hrs | Intermediate | [Start](http://introtodeeplearning.com/) |
| **Stanford CS229: ML** | Stanford | Full Semester | Advanced | [Start](https://cs229.stanford.edu/) |
| **Stanford CS231n: CNNs** | Stanford | Full Semester | Advanced | [Start](http://cs231n.stanford.edu/) |
| **Stanford CS224n: NLP** | Stanford | Full Semester | Advanced | [Start](http://web.stanford.edu/class/cs224n/) |

## YouTube Channels (Free Visual Learning)

| Channel | Best For | Link |
|---------|----------|------|
| **3Blue1Brown** | Math intuition (linear algebra, calculus, neural networks) | [Channel](https://www.youtube.com/@3blue1brown) |
| **StatQuest (Josh Starmer)** | Statistics & ML algorithms explained simply | [Channel](https://www.youtube.com/@statquest) |
| **sentdex** | Python programming & ML projects | [Channel](https://www.youtube.com/@sentdex) |
| **Krish Naik** | End-to-end ML projects & deployment | [Channel](https://www.youtube.com/@krishnaik06) |
| **Tech With Tim** | Python & ML for beginners | [Channel](https://www.youtube.com/@TechWithTim) |
| **freeCodeCamp** | Full-length courses (Python, ML, Deep Learning) | [Channel](https://www.youtube.com/@freecodecamp) |
| **Andrej Karpathy** | Neural networks deep dives | [Channel](https://www.youtube.com/@AndrejKarpathy) |
| **Two Minute Papers** | AI research explained in 2 minutes | [Channel](https://www.youtube.com/@TwoMinutePapers) |
| **Yannic Kilcher** | ML paper explanations | [Channel](https://www.youtube.com/@YannicKilcher) |
| **CodeEmporium** | ML concepts visualized | [Channel](https://www.youtube.com/@CodeEmporium) |
| **Daniel Bourke** | Full PyTorch & TensorFlow courses (25+ hrs each) | [Channel](https://www.youtube.com/@mrdbourke) |
| **Nicholas Renotte** | Practical ML projects & deployment | [Channel](https://www.youtube.com/@NicholasRenotte) |
| **Jeff Heaton** | University ML/DL lectures (free) | [Channel](https://www.youtube.com/@HeatonResearch) |

## Free Books & References

| Book | Author | Topics | Link |
|------|--------|--------|------|
| **Python Data Science Handbook** | Jake VanderPlas | NumPy, Pandas, Matplotlib, Scikit-Learn | [Read Free](https://jakevdp.github.io/PythonDataScienceHandbook/) |
| **An Introduction to Statistical Learning** | James, Witten, et al. | Statistics, ML theory | [Read Free](https://www.statlearning.com/) |
| **Deep Learning** | Ian Goodfellow et al. | Deep learning theory | [Read Free](https://www.deeplearningbook.org/) |
| **Mathematics for Machine Learning** | Deisenroth et al. | Math foundations | [Read Free](https://mml-book.github.io/) |
| **Dive into Deep Learning** | Zhang et al. | Interactive deep learning | [Read Free](https://d2l.ai/) |
| **Hands-On ML (Companion Notebooks)** | Aurelien Geron | Practical ML with Scikit-Learn & TF | [Notebooks](https://github.com/ageron/handson-ml3) |
| **NLTK Book** | Bird, Klein, Loper | NLP with Python | [Read Free](https://www.nltk.org/book/) |
| **Forecasting: Principles & Practice** | Rob Hyndman | Time series forecasting | [Read Free](https://otexts.com/fpp3/) |
| **Neural Networks & Deep Learning** | Michael Nielsen | DL from scratch | [Read Free](http://neuralnetworksanddeeplearning.com/) |
| **An Introduction to Statistical Learning** | James, Witten, et al. | Statistics, ML theory (with Python!) | [Read Free](https://www.statlearning.com/) |

## Essential Blogs & Visual Guides

| Blog / Guide | Author | Why It's Amazing | Link |
|-------------|--------|------------------|------|
| **The Illustrated Transformer** | Jay Alammar | Best visual guide to Transformers ever made | [Read](https://jalammar.github.io/illustrated-transformer/) |
| **The Illustrated GPT-2** | Jay Alammar | Visual guide to GPT architecture | [Read](https://jalammar.github.io/illustrated-gpt2/) |
| **The Illustrated BERT** | Jay Alammar | Visual guide to BERT | [Read](https://jalammar.github.io/illustrated-bert/) |
| **The Illustrated Word2Vec** | Jay Alammar | Visual guide to word embeddings | [Read](https://jalammar.github.io/illustrated-word2vec/) |
| **The Annotated Transformer** | Harvard NLP | Line-by-line Transformer implementation | [Read](https://nlp.seas.harvard.edu/annotated-transformer/) |
| **Learn PyTorch for Deep Learning** | Daniel Bourke | Free comprehensive PyTorch course | [Read](https://www.learnpytorch.io/) |
| **Made With ML** | Goku Mohandas | End-to-end MLOps course | [Read](https://madewithml.com/) |
| **ML Design Patterns** | Chip Huyen | ML systems design guide | [Read](https://stanford-cs329s.github.io/) |

## Essential GitHub Repositories

| Repository | Stars | Description | Link |
|------------|-------|-------------|------|
| **microsoft/ML-For-Beginners** | 70k+ | 12-week ML curriculum | [Repo](https://github.com/microsoft/ML-For-Beginners) |
| **microsoft/Data-Science-For-Beginners** | 30k+ | 10-week data science curriculum | [Repo](https://github.com/microsoft/Data-Science-For-Beginners) |
| **ageron/handson-ml3** | 7k+ | Hands-On ML notebooks | [Repo](https://github.com/ageron/handson-ml3) |
| **jakevdp/PythonDataScienceHandbook** | 42k+ | Python Data Science Handbook | [Repo](https://github.com/jakevdp/PythonDataScienceHandbook) |
| **josephmisiti/awesome-machine-learning** | 65k+ | Curated list of ML frameworks | [Repo](https://github.com/josephmisiti/awesome-machine-learning) |
| **academic/awesome-datascience** | 25k+ | Awesome Data Science resources | [Repo](https://github.com/academic/awesome-datascience) |
| **eugeneyan/applied-ml** | 27k+ | ML applied in production | [Repo](https://github.com/eugeneyan/applied-ml) |
| **donnemartin/data-science-ipython-notebooks** | 27k+ | DS notebooks collection | [Repo](https://github.com/donnemartin/data-science-ipython-notebooks) |
| **visenger/awesome-mlops** | 12k+ | MLOps resources | [Repo](https://github.com/visenger/awesome-mlops) |
| **labmlai/annotated_deep_learning_paper_implementations** | 55k+ | Annotated paper implementations | [Repo](https://github.com/labmlai/annotated_deep_learning_paper_implementations) |
| **karpathy/nanoGPT** | 36k+ | Build GPT from scratch | [Repo](https://github.com/karpathy/nanoGPT) |
| **DataTalksClub/mlops-zoomcamp** | 11k+ | Free MLOps course | [Repo](https://github.com/DataTalksClub/mlops-zoomcamp) |
| **DataTalksClub/machine-learning-zoomcamp** | 9k+ | Free ML course with deployment | [Repo](https://github.com/DataTalksClub/machine-learning-zoomcamp) |
| **mrdbourke/machine-learning-roadmap** | 10k+ | Visual ML learning roadmap | [Repo](https://github.com/mrdbourke/machine-learning-roadmap) |
| **chiphuyen/machine-learning-systems-design** | 9k+ | ML systems design resources | [Repo](https://github.com/chiphuyen/machine-learning-systems-design) |
| **roboflow/notebooks** | 5k+ | Ready-to-run CV Colab notebooks | [Repo](https://github.com/roboflow/notebooks) |

## Kaggle Competitions for Practice

| Competition | Type | Difficulty | Link |
|-------------|------|------------|------|
| **Titanic** | Classification | Beginner | [Start](https://www.kaggle.com/competitions/titanic) |
| **House Prices** | Regression | Beginner | [Start](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) |
| **Digit Recognizer** | Computer Vision | Beginner | [Start](https://www.kaggle.com/competitions/digit-recognizer) |
| **NLP Disaster Tweets** | NLP | Beginner | [Start](https://www.kaggle.com/competitions/nlp-getting-started) |
| **Store Sales Forecasting** | Time Series | Intermediate | [Start](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) |
| **Dogs vs Cats** | Computer Vision | Intermediate | [Start](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition) |
| **Credit Card Fraud** | Anomaly Detection | Intermediate | [Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |

## Interactive Tools & Playgrounds

| Tool | What It Does | Link |
|------|-------------|------|
| **TensorFlow Playground** | Visualize neural networks | [Play](https://playground.tensorflow.org/) |
| **CNN Explainer** | See inside a CNN | [Play](https://poloclub.github.io/cnn-explainer/) |
| **Seeing Theory** | Interactive probability & statistics | [Play](https://seeing-theory.brown.edu/) |
| **Google Colab** | Free GPU/TPU notebooks | [Start](https://colab.research.google.com/) |
| **Kaggle Notebooks** | Free GPU notebooks + datasets | [Start](https://www.kaggle.com/code) |
| **Weights & Biases** | Experiment tracking (free tier) | [Start](https://wandb.ai/) |

## Hugging Face Free Courses

| Course | Description | Link |
|--------|-------------|------|
| **NLP Course** | Transformers, tokenization, fine-tuning (12 chapters) | [Start](https://huggingface.co/learn/nlp-course/chapter1/1) |
| **Computer Vision Course** | CNNs and vision transformers | [Start](https://huggingface.co/learn/computer-vision-course) |
| **Audio Course** | Speech recognition, audio classification | [Start](https://huggingface.co/learn/audio-course) |
| **Deep RL Course** | Deep reinforcement learning | [Start](https://huggingface.co/learn/deep-rl-course) |
| **Diffusion Models Course** | Image generation with diffusers | [Start](https://huggingface.co/learn/diffusion-course) |
| **AI Cookbook** | Ready-to-run practical notebooks | [Start](https://huggingface.co/learn/cookbook) |

## Free Certifications & Extended Courses

| Certification / Course | Provider | Cost | Link |
|------------------------|----------|------|------|
| **ML Crash Course (Certificate)** | Google | Free | [Start](https://developers.google.com/machine-learning/crash-course) |
| **Elements of AI (2 ECTS Credits)** | University of Helsinki | Free | [Start](https://www.elementsofai.com/) |
| **Deep Learning Specialization (Audit)** | DeepLearning.AI / Coursera | Free audit | [Start](https://www.coursera.org/specializations/deep-learning) |
| **ML Specialization (Audit)** | Andrew Ng / Coursera | Free audit | [Start](https://www.coursera.org/specializations/machine-learning-introduction) |
| **TensorFlow Developer Prep (Audit)** | DeepLearning.AI / Coursera | Free audit | [Start](https://www.coursera.org/professional-certificates/tensorflow-in-practice) |
| **IBM AI Engineering (Audit)** | IBM / Coursera | Free audit | [Start](https://www.coursera.org/professional-certificates/ai-engineer) |
| **AWS ML Foundations** | AWS Skill Builder | Free | [Start](https://explore.skillbuilder.aws/learn/course/external/view/elearning/17208/aws-machine-learning-foundations) |
| **Google Cloud AI Skills** | Google Cloud | Free labs | [Start](https://www.cloudskillsboost.google/) |
| **CS50 Python (Harvard)** | Harvard / edX | Free | [Start](https://cs50.harvard.edu/python/) |
| **DataTalksClub MLOps Zoomcamp** | Community | Free | [Start](https://github.com/DataTalksClub/mlops-zoomcamp) |
| **DataTalksClub ML Zoomcamp** | Community | Free | [Start](https://github.com/DataTalksClub/machine-learning-zoomcamp) |
| **Hugging Face NLP Course** | Hugging Face | Free | [Start](https://huggingface.co/learn/nlp-course/chapter1/1) |
| **W&B Free Courses** | Weights & Biases | Free | [Start](https://www.wandb.courses/) |

> **Pro Tip:** On Coursera, click "Audit this course" to access all video content for free. You only pay if you want a certificate.

---

# After the 24 Hours: What's Next?

## Your AI Engineer Roadmap

```
WEEK 1-2: Solidify Foundations
  |-- Complete all Kaggle Learn courses
  |-- Finish 3 Kaggle competitions (get bronze medal)
  |-- Read "Python Data Science Handbook" cover-to-cover

MONTH 1: Specialize
  |-- Choose: Computer Vision OR NLP OR Time Series
  |-- Complete fast.ai course
  |-- Build 2 portfolio projects

MONTH 2: Production Skills
  |-- Learn Docker & Kubernetes basics
  |-- Study MLOps (Made With ML course)
  |-- Deploy a model to cloud (GCP/AWS free tier)
  |-- Learn CI/CD for ML pipelines

MONTH 3: Job Ready
  |-- Build 3-5 portfolio projects on GitHub
  |-- Contribute to open-source ML projects
  |-- Write blog posts about your projects
  |-- Start applying for AI Engineer positions
```

## Portfolio Project Ideas (No LLMs Required)

1. **Real-time Fraud Detection System** - API + dashboard
2. **Medical Image Classifier** - X-ray classification with CNNs
3. **Stock Price Predictor** - Time series + web dashboard
4. **Customer Churn Predictor** - Full pipeline with deployment
5. **Recommendation Engine** - Movie/product recommender
6. **Object Detection System** - YOLO-based detection
7. **Sentiment Analysis Dashboard** - Real-time social media analysis
8. **Anomaly Detection System** - For IoT/manufacturing data
9. **Image Segmentation Pipeline** - Medical or satellite imagery
10. **AutoML Pipeline** - Automated model selection & tuning

## Key Tools Every AI Engineer Should Know

| Category | Tools |
|----------|-------|
| **Languages** | Python, SQL |
| **Data** | Pandas, NumPy, Polars |
| **ML** | Scikit-Learn, XGBoost, LightGBM |
| **Deep Learning** | TensorFlow/Keras, PyTorch |
| **Computer Vision** | OpenCV, Pillow, torchvision |
| **NLP** | spaCy, NLTK, Gensim |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Deployment** | FastAPI, Flask, Streamlit, Gradio |
| **MLOps** | MLflow, DVC, Weights & Biases |
| **Cloud** | GCP (Vertex AI), AWS (SageMaker), Azure ML |
| **Containers** | Docker, Kubernetes |
| **Data Engineering** | Apache Spark, Airflow |
| **Databases** | PostgreSQL, MongoDB, Redis |
| **Version Control** | Git, GitHub |

---

## Contributing

This playbook is open-source and community-driven. If you find better resources, have corrections, or want to add content:

1. Fork this repository
2. Create a branch (`git checkout -b improve-hour-5`)
3. Add your improvements
4. Submit a Pull Request

## Support

If this playbook helped you on your AI engineering journey, please:
- Star this repository
- Share it with others who want to learn AI
- Create an issue if you find broken links or errors

---

<p align="center">
  <b>Built with determination by <a href="https://github.com/loaiabdalslam">Loaii Abdalslam</a></b><br>
  <i>"The best time to start learning AI was yesterday. The second best time is now."</i><br><br>
  <img src="https://img.shields.io/badge/Made_With-Love_&_Code-red?style=for-the-badge" alt="Made with Love"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License"/>
</p>

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

All linked external resources are property of their respective owners and are provided for educational purposes.
