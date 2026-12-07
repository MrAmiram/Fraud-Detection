# Credit Card Fraud Detection | تشخیص تقلب در تراکنش‌های بانکی

An educational machine learning project comparing four classifiers on a highly imbalanced credit-card dataset.

یک پروژهٔ دانشگاهی برای یادگیری مراحل یادگیری ماشین و مقایسهٔ چهار مدل در تشخیص تراکنش‌های تقلبی.

[English](#english) · [فارسی](#persian)

<a id="english"></a>

## English

### About this project

This project explores how to detect rare fraudulent transactions using Python, scikit-learn, XGBoost, and LightGBM. Four Jupyter notebooks walk through data exploration, preprocessing, training, and evaluation. Small reusable classes keep the notebook code readable.

This is a university learning project. The results describe one benchmark experiment; the repository does not provide a banking service or a production deployment.

### What it covers

- Data validation and exploratory analysis: class balance, distributions, correlations, and duplicates.
- Reproducible, stratified 80/20 train/test split with seed 42.
- StandardScaler for Amount and Time, fitted **only on the training split** and reused on the test split.
- Training-only resampling: SMOTE by default, with random undersampling and SMOTETomek available in the Python API.
- Logistic Regression, Random Forest, XGBoost, and LightGBM.
- Precision, recall, F1, ROC-AUC, average precision (AP), accuracy, and confusion matrices.
- ROC and precision-recall curves, comparison charts, CSV reports, and locally saved models.

### Dataset

Download [Credit Card Fraud Detection (ULB / Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place the extracted CSV at `data/creditcard.csv`.

**Original source:** [Machine Learning Group – ULB: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Kaggle dataset identifier: `mlg-ulb/creditcardfraud`; file: [`creditcard.csv`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data?select=creditcard.csv).

Use the dataset page's **Download** button (a Kaggle account may be required), extract the archive, and copy `creditcard.csv` into `data/`. The local file has 150,828,752 bytes and the schema and class counts below. Download the original dataset rather than a balanced or modified derivative.

The local CSV used in this experiment has:

| Property | Value |
| --- | --- |
| Transactions | 284,807 |
| Normal / fraudulent | 284,315 / 492 |
| Fraud prevalence | 0.1727% |
| Input features | 30: Time, Amount, V1–V28 |
| Target | Class: 0 = normal, 1 = fraud |
| Missing values | 0 |
| Exact duplicate rows | 1,081 |

V1–V28 are anonymized PCA components. Read the dataset page for provenance and reuse terms. The dataset is downloaded separately and is excluded from new Git commits.

### Repository layout

```text
Fraud-Detection/
├── data/                        # Local CSV and processed arrays (ignored)
├── notebooks/
│   ├── 01_eda.ipynb             # Exploration and data quality
│   ├── 02_preprocessing.ipynb   # Split, scale, resample, save scaler
│   ├── 03_modeling.ipynb        # Train and save four models
│   └── 04_evaluation.ipynb      # Metrics, plots, CSV comparison
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   └── evaluation.py
├── tests/test_workflow.py       # Regression and small integration checks
├── results/
│   ├── models/                 # Locally generated estimators (ignored)
│   ├── plots/                  # Comparison charts
│   ├── model_comparison.csv
│   └── training_times.csv
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

### Setup and execution

The verified runtime is **Python 3.13 on Windows**. Core package versions are pinned in `requirements.txt`; other Python versions have not been verified.

```bash
git clone https://github.com/MrAmiram/Fraud-Detection.git
cd Fraud-Detection
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install and launch Jupyter:

```bash
python -m pip install -r requirements.txt
python -m notebook
```

Select this environment as the notebook kernel. Run **all cells in notebooks 01 → 02 → 03 → 04**, in order. Notebook 01 is exploratory; 02–04 form the training workflow. Kernels can start in the repository root or the notebooks directory.

Notebook 02 creates `data/processed/` and saves the four NumPy arrays plus `preprocessing.joblib` (fitted scaler, scaled column names, and original feature order). Notebook 03 saves the four estimators and training times; notebook 04 regenerates evaluation reports and plots. Rerun 02–04 after changing the data or preprocessing so artifacts stay consistent. Full SMOTE roughly doubles the majority-class training sample count, so training uses more memory and time than the raw split.

### Python example

Run from the repository root after installing dependencies and downloading the CSV:

```python
from src.data_loader import DataLoader
from src.preprocessing import Preprocessing
from src.models import FraudDetectionModels
from src.evaluation import ModelEvaluator

loader = DataLoader("data/creditcard.csv")
loader.load_data()
x_train, x_test, y_train, y_test = loader.split_data()

prep = Preprocessing()
x_train, x_test = prep.scale_features(x_train, x_test)
x_train, y_train = prep.handle_imbalance(x_train, y_train, method="smote")

registry = FraudDetectionModels()
registry.initialize_models()
trained = registry.train_all_models(x_train, y_train)

evaluator = ModelEvaluator()
reports = {}
for name, result in trained.items():
    metrics, matrix, predictions, scores = evaluator.evaluate_model(
        result["model"], x_test, y_test, model_name=name
    )
    reports[name] = metrics

print(evaluator.compare_models(reports))
```

The saved estimators expect **preprocessed features in the training column order**. For new raw transactions, use the saved scaler's `transform()` on Amount and Time and preserve the feature order stored in `preprocessing.joblib`. Do not fit a new scaler or apply SMOTE to inference/test data. Only load trusted local pickle/joblib files.

### Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9978 | 0.4279 | 0.8776 | 0.5753 | 0.9836 | 0.8075 |
| XGBoost | 0.9969 | 0.3455 | 0.8673 | 0.4942 | 0.9760 | 0.8270 |
| LightGBM | 0.9967 | 0.3268 | 0.8469 | 0.4716 | 0.9773 | 0.7993 |
| Logistic Regression | 0.9742 | 0.0580 | 0.9184 | 0.1092 | 0.9699 | 0.7249 |

These figures come from the corrected workflow on the complete local CSV with seed 42, an 80/20 stratified split, training-only scaling, SMOTE, and default model parameters.

Accuracy alone is misleading: predicting every transaction as normal already scores about 99.83%. Read precision and recall together, inspect the confusion matrices, and use AP to summarize the precision-recall tradeoff. AP here is scikit-learn's average precision, not trapezoidal PR-AUC. Classification metrics use each estimator's default decision rule; no threshold optimization is performed.

![Precision-recall comparison](results/plots/precision_recall_comparison.png)

The complete values are in [model_comparison.csv](results/model_comparison.csv); measured training durations are in [training_times.csv](results/training_times.csv). Runtime varies with hardware.

### Checks and limitations

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m black --check src tests
```

The tests cover training-only scaling, input validation, stratified reproducibility, resampling, evaluation edge cases, and a small training run for all four models.

For a manageable university experiment, this project uses one random stratified holdout, fixed hyperparameters, and default decision thresholds. It has no cross-validation, threshold tuning, probability calibration, or chronological evaluation. Exact duplicates are reported in EDA and retained in this baseline; identical records may therefore occur across splits and make estimates optimistic. Exploring deduplication and a chronological split would be useful follow-up experiments. EDA correlations are descriptive and are not used to select model features.

No license file has been selected for this repository; no MIT or other software-license claim is made here. Dataset terms are separate.

---

<a id="persian"></a>

## فارسی

### معرفی پروژه

این پروژهٔ دانشگاهی برای یادگیری تشخیص تراکنش‌های تقلبی با پایتون ساخته شده است. چهار نوت‌بوک، مراحل شناخت داده، پیش‌پردازش، آموزش و ارزیابی را نشان می‌دهند. کدهای مشترک هم در پوشهٔ `src` قرار دارند تا نوت‌بوک‌ها خواناتر باشند.

هدف، یادگیری و مقایسهٔ مدل‌ها روی یک دیتاست مشخص است. خروجی پروژه یک آزمایش آموزشی است و سرویس آمادهٔ استفاده در بانک محسوب نمی‌شود.

### قابلیت‌ها و روش کار

۱. بررسی کیفیت داده، توزیع کلاس‌ها، همبستگی‌ها و ردیف‌های تکراری.
۲. تقسیم تصادفی و طبقه‌بندی‌شدهٔ داده به ۸۰٪ آموزش و ۲۰٪ تست با بذر ثابت ۴۲.
۳. مقیاس‌بندی Amount و Time با آماره‌های **فقط دادهٔ آموزش** و استفاده از همان مقیاس‌ساز برای تست.
۴. متعادل‌سازی **فقط دادهٔ آموزش** با SMOTE؛ روش‌های undersample و smotetomek هم در کلاس پیش‌پردازش در دسترس‌اند.
۵. آموزش Logistic Regression، Random Forest، XGBoost و LightGBM.
۶. محاسبهٔ Accuracy، Precision، Recall، F1، ROC-AUC و Average Precision و رسم ماتریس درهم‌ریختگی و منحنی‌ها.

### دیتاست

**منبع اصلی:** [Credit Card Fraud Detection از گروه یادگیری ماشین ULB در Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)، با شناسهٔ `mlg-ulb/creditcardfraud`. فایل مورد استفاده [`creditcard.csv`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data?select=creditcard.csv) است.

در صفحهٔ دیتاست روی **Download** بزنید (ممکن است ورود به حساب Kaggle لازم باشد)، فایل فشرده را استخراج کنید و CSV را در `data/creditcard.csv` قرار دهید. اندازهٔ فایل محلی ۱۵۰٬۸۲۸٬۷۵۲ بایت است و مشخصات آن در ادامه آمده است. نسخهٔ اصلی را دریافت کنید؛ نسخه‌های متعادل‌شده یا تغییر‌یافته، نتایج همین آزمایش را بازتولید نمی‌کنند. منبع و شرایط استفاده نیز در صفحهٔ اصلی توضیح داده شده‌اند.

نسخهٔ محلی شامل ۲۸۴٬۸۰۷ تراکنش، ۳۰ ویژگی و ستون هدف Class است. تعداد تقلب‌ها ۴۹۲ مورد، معادل حدود ۰٫۱۷۲۷٪ کل داده است. مقدار صفر یعنی تراکنش عادی و یک یعنی تقلب. ستون‌های V1 تا V28 مؤلفه‌های ناشناس‌شدهٔ PCA هستند؛ Time و Amount هم در ورودی وجود دارند. دادهٔ محلی مقدار گمشده ندارد و ۱٬۰۸۱ ردیف کاملاً تکراری دارد.

### نصب و اجرا

محیط بررسی‌شده **پایتون ۳٫۱۳ روی ویندوز** است. سازگاری نسخه‌های دیگر پایتون بررسی نشده است.

```powershell
git clone https://github.com/MrAmiram/Fraud-Detection.git
cd Fraud-Detection
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m notebook
```

در لینوکس یا مک، محیط را با `python3 -m venv .venv` بسازید و با `source .venv/bin/activate` فعال کنید. در Jupyter، کرنل همین محیط را انتخاب کنید و تمام سلول‌های نوت‌بوک‌ها را به ترتیب اجرا کنید:

| مرحله | فایل | کارکرد |
| --- | --- | --- |
| ۱ | `01_eda.ipynb` | شناخت داده، نمودارها و بررسی کیفیت |
| ۲ | `02_preprocessing.ipynb` | تقسیم، مقیاس‌بندی و SMOTE |
| ۳ | `03_modeling.ipynb` | آموزش چهار مدل و ذخیرهٔ زمان آموزش |
| ۴ | `04_evaluation.ipynb` | ارزیابی و تولید جدول و نمودارها |

شروع کرنل از ریشهٔ پروژه یا پوشهٔ notebooks پشتیبانی می‌شود. نوت‌بوک اول تحلیلی است؛ اجرای مراحل ۲ تا ۴ زنجیرهٔ آموزش و ارزیابی را کامل می‌کند. پس از تغییر داده یا پیش‌پردازش، مراحل ۲ تا ۴ را دوباره اجرا کنید.

ساختار کامل پوشه‌ها و نمونهٔ استفادهٔ مستقیم از کلاس‌ها در بخش انگلیسی همین فایل آمده است. کلاس‌ها به ترتیب DataLoader، Preprocessing، FraudDetectionModels و ModelEvaluator هستند.

### خروجی‌ها و نتایج

- `data/processed/`: آرایه‌های آموزش و تست و فایل `preprocessing.joblib` شامل مقیاس‌ساز آموزش‌دیده و ترتیب ویژگی‌ها.
- `results/models/`: چهار مدل آموزش‌دیده.
- `results/model_comparison.csv`: جدول کامل معیارها.
- `results/training_times.csv`: زمان آموزش هر مدل.
- `results/plots/`: ماتریس‌های درهم‌ریختگی، منحنی ROC، منحنی Precision–Recall و نمودار مقایسه.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9978 | 0.4279 | 0.8776 | 0.5753 | 0.9836 | 0.8075 |
| XGBoost | 0.9969 | 0.3455 | 0.8673 | 0.4942 | 0.9760 | 0.8270 |
| LightGBM | 0.9967 | 0.3268 | 0.8469 | 0.4716 | 0.9773 | 0.7993 |
| Logistic Regression | 0.9742 | 0.0580 | 0.9184 | 0.1092 | 0.9699 | 0.7249 |

جدول از اجرای اصلاح‌شده روی تمام دیتاست محلی، تقسیم طبقه‌بندی‌شده، بذر ۴۲ و SMOTE به دست آمده است. زمان اجرا به سخت‌افزار بستگی دارد؛ SMOTE هم حجم دادهٔ آموزش را افزایش می‌دهد.

دقت کلی به‌تنهایی معیار مناسبی نیست: اگر همهٔ تراکنش‌ها را عادی پیش‌بینی کنیم، همین حالا حدود ۹۹٫۸۳٪ دقت می‌گیریم. Precision نشان می‌دهد چه سهمی از هشدارها درست بوده‌اند و Recall نشان می‌دهد چه سهمی از تقلب‌ها شناسایی شده‌اند. F1 بین این دو توازن ایجاد می‌کند و Average Precision یا AP خلاصه‌ای از منحنی Precision–Recall است؛ AP در اینجا با روش scikit-learn محاسبه می‌شود و با مساحت ذوزنقه‌ای زیر منحنی یکی نیست. آستانهٔ تصمیم مدل‌ها تنظیم نشده است.

مدل ذخیره‌شده، ورودی پیش‌پردازش‌شده با ترتیب ستون‌های زمان آموزش می‌خواهد. برای دادهٔ جدید، روی Amount و Time از `transform()` مقیاس‌ساز ذخیره‌شده استفاده کنید و ترتیب ستون‌های ثبت‌شده در `preprocessing.joblib` را رعایت کنید. روی دادهٔ جدید یا تست، مقیاس‌ساز را دوباره آموزش ندهید و SMOTE اجرا نکنید. فایل‌های pickle و joblib را فقط از منبع قابل‌اعتماد بارگذاری کنید.

### بررسی کد و محدودیت‌ها

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m black --check src tests
```

تست‌ها، استفاده از آماره‌های آموزش برای مقیاس‌بندی، اعتبارسنجی ورودی، تکرارپذیری تقسیم، متعادل‌سازی، حالت‌های مرزی ارزیابی و آموزش کوچک هر چهار مدل را بررسی می‌کنند.

برای ساده ماندن پروژه، فقط یک تقسیم تصادفی با پارامترهای ثابت و آستانهٔ پیش‌فرض استفاده شده است؛ اعتبارسنجی متقاطع، تنظیم آستانه، کالیبراسیون احتمال و ارزیابی زمانی انجام نشده‌اند. ردیف‌های تکراری در EDA گزارش می‌شوند و در این آزمایش حذف نشده‌اند؛ بنابراین ممکن است نمونه‌های یکسان بین آموزش و تست قرار بگیرند و ارزیابی خوش‌بینانه شود. حذف تکراری‌ها و تقسیم زمانی می‌توانند موضوع ادامهٔ پروژه باشند. همبستگی‌های EDA صرفاً توصیفی‌اند و برای انتخاب ویژگی مدل‌ها استفاده نشده‌اند.

دیتاست، آرایه‌های میانی، مدل‌ها و کش پایتون در تاریخچهٔ منتشرشدهٔ این مخزن نگهداری نمی‌شوند. پس از دریافت جداگانهٔ دیتاست، این فایل‌ها به‌صورت محلی تولید و توسط `.gitignore` از ثبت مجدد در گیت کنار گذاشته می‌شوند. جدول‌های نتایج و نمودارها در مخزن قرار دارند.

برای کد پروژه هنوز فایل مجوز انتخاب نشده است؛ در این README ادعای مجوز MIT یا مجوز نرم‌افزاری دیگری مطرح نشده است. شرایط استفاده از دیتاست نیز جداگانه است.
