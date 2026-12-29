# CardShield AI - Project Presentation Guide

Yeh guide project ko samajhne, demo karne aur presentation mein explain karne ke liye hai. Ismein current code ke implemented features bataye gaye hain; jahan koi feature limited ya demo-purpose hai, wahan uska note bhi diya gaya hai.

## 1. Project ek nazar mein

**CardShield AI** ek Streamlit web application hai jo credit-card transaction data ko analyze karke fraud risk ka estimate dikhata hai. Ismein pretrained **LSTM**, **Random Forest**, aur **XGBoost** models, individual transaction scan, CSV batch analysis, model analytics, aur user-uploaded CSV par Random Forest/XGBoost training ka workflow hai.

> **Scope note:** App ka main use case transaction fraud detection hai. Isse har tarah ke credit scam ya loan application fraud ka production-ready detector na batayein.

## 2. Problem aur project ka goal

Fraudulent transactions aam transactions ke muqable bahut kam hoti hain. Is class imbalance ke kaaran model ko train karna aur fraud cases ko pehchanna mushkil hota hai. Project ka goal transaction features se fraud probability estimate karna aur result ko **Safe**, **Suspicious**, ya **Critical Risk** ke roop mein dikhana hai.

Yeh tool human decision-making ko support karne wala prototype hai; model ka result apne aap mein final financial decision nahi hai.

## 3. Dataset

Repository mein `data/creditcard.csv` dataset hai. Is file ko inspect karne par:

- **284,807 rows** aur **31 columns** mile.
- `Class` target column hai: `0` legitimate, `1` fraud.
- `Time`, `Amount`, `V1`-`V28`, aur `Class` columns hain.
- Class 0: **284,315** rows (lagbhag **99.8273%**).
- Class 1: **492** rows (lagbhag **0.1727%**).
- Is imbalance ki wajah se training pipeline mein SMOTE training split par apply hota hai.

`V1`-`V28` anonymized/PCA-transformed features hain. Inke original business meanings is app mein available nahi hain.

## 4. Application ke main sections

Sidebar se in pages par ja sakte hain:

### Dashboard

- Active model count, 30 input features, hybrid model setup aur 3 risk tiers dikhata hai.
- Model architecture aur configured risk cutoffs ka overview deta hai.
- ROC-AUC plot tab dikhata hai jab `outputs/roc_auc_curve.png` available ho.

### Real-Time Scan

- Ek transaction ke liye Amount aur Time enter karte hain.
- **Quick Scan** mein V1-V28 zero set hote hain; **Advanced Scan** mein user in 28 features ko bhi enter kar sakta hai.
- Ek model ya available models ka simple average ensemble select kiya ja sakta hai.
- Probability, predicted class, risk tier aur illustrative suggested action dikhte hain.

### Batch Analysis

- CSV upload karke preview, numeric summary, missing values, distributions, box plots aur correlation heatmap dikhata hai.
- Agar supported target-column name milta hai to target distribution dikhata hai.
- Available model se rows par predictions nikalta hai; result table aur downloadable CSV deta hai.

### Model Analytics

- `outputs/` folder mein available training plots dikhata hai.
- Random Forest model available ho to feature-importance plot dikhata hai.

### Train Your Model

- Apna CSV upload karne, target column chunne, test split, Random Forest trees, XGBoost rounds aur optional SMOTE configure karne deta hai.
- Random Forest aur XGBoost ko train karta hai aur metrics/plots/predictions dikhata hai.
- Is UI workflow ke trained models current code mein automatically `saved_models/` mein persist nahi hote.

## 5. Machine-learning workflow

### Saved-model training (`main.py`)

1. `data/creditcard.csv` load hoti hai.
2. `Amount` aur `Time` ko alag-alag `RobustScaler` se transform kiya jata hai; `V1`-`V28` retained rehte hain.
3. Data ko stratified 80/20 train-test split mein baanta jata hai.
4. SMOTE sirf training split par minority class ko oversample karta hai.
5. LSTM, Random Forest, aur XGBoost train hote hain.
6. Classification report print hoti hai aur model artifacts `saved_models/` mein save hote hain.
7. `outputs/` mein class distribution, LSTM training/validation loss, LSTM/RF confusion matrices aur LSTM/RF ROC-AUC plots banaye jate hain.

### Model notes

- **LSTM:** 32 hidden units, sigmoid output, binary cross-entropy loss aur Adam optimizer. Training maximum 15 epochs chalti hai, validation loss improve na ho to early stopping hoti hai.
- **Random Forest:** 100 trees, max depth 12.
- **XGBoost:** 200 estimators, max depth 8, learning rate 0.1; class imbalance ke liye `scale_pos_weight`.
- **Ensemble:** App available models ki fraud probabilities ka simple arithmetic mean leta hai. Yeh separately trained meta-model nahi hai.

### Input features aur risk cutoffs

- Model ko **30 features** milte hain: `V1`-`V28`, scaled Amount, scaled Time.
- Predicted class ka threshold `0.5` hai.
- Risk tier alag cutoffs se decide hota hai:
  - `< 0.25`: Safe
  - `0.25` se `< 0.70`: Suspicious
  - `>= 0.70`: Critical Risk
- UI actions jaise auto-approve, manual review ya block illustrative recommendations hain; app kisi payment ko asal mein authorize ya block nahi karta.

## 6. Important implementation caveats

Presentation mein project ko sahi tarah represent karne ke liye in points ko mention karein:

1. **Quick Scan approximate hai:** PCA features `V1`-`V28` zero rahte hain, isliye sirf Amount/Time wala result full-featured prediction ke barabar nahi samajhna chahiye.
2. **LSTM temporal sequence nahi dekh raha:** Preprocessing har transaction ko shape `(1, 30)` deta hai—sequence length 1. Is implementation mein LSTM recurrent model hai, lekin multiple time steps ka transaction history input nahi leta.
3. **Scaler fitting mein leakage risk:** `src/preprocessing.py` scalers ko train-test split se pehle poore dataset par fit karta hai. Formal evaluation ke liye scalers ko sirf training split par fit karke test data par transform karna behtar hai.
4. **Custom CSV feature mapping generic hai:** Batch Analysis `V1`-`V28` columns absent hone par unhe zero se fill karta hai aur unmatched columns ko expected model slots mein automatically map nahi karta. Isliye arbitrary dataset ka prediction meaningful hone ki guarantee nahi hai; compatible feature schema zaroori hai.
5. **Thresholds/calibration production policy nahi hain:** Risk bands fixed cutoffs hain. Probability calibration, business costs, prospective validation aur human review policy is app se establish nahi hote.
6. **Authentication production-grade deployment ka substitute nahi:** Login state aur `users.json` local prototype ke liye hain. Deployment se pehle secure identity provider, secrets management, access controls aur data-protection review chahiye.
7. **Metrics ko measured run se hi quote karein:** Training script chalaye bina accuracy, precision, recall ya ROC-AUC numbers claim na karein. Fraud ke case mein recall, precision, PR-AUC aur false-positive impact ko accuracy ke saath discuss karein.

## 7. Repository files

| Path | Role |
|---|---|
| `app.py` | Streamlit UI, authentication, preprocessing helpers, prediction aur app pages |
| `main.py` | Dataset par LSTM/Random Forest/XGBoost training, evaluation aur saving |
| `src/preprocessing.py` | Dataset loading, feature scaling, split, SMOTE aur LSTM input reshape |
| `src/models.py` | LSTM architecture aur Random Forest factory |
| `src/evaluate.py` | Risk-tier helper aur evaluation plots |
| `data/creditcard.csv` | Credit-card transaction dataset |
| `saved_models/` | Trained model files aur Amount/Time scalers |
| `outputs/` | Training/evaluation plots |
| `assets/hero_shield.png` | Login screen hero image |
| `users.json` | Local app user records |
| `requirements.txt` | Python dependency list |
| `README.md` | Repository overview and setup notes |

## 8. Run karne ka tareeqa

PowerShell mein repository folder ke andar:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

App start karein:

```powershell
streamlit run app.py
```

Default training/evaluation run karne ke liye, alag terminal mein:

```powershell
python main.py
```

Training ko complete hone mein waqt lag sakta hai. Yeh command saved models aur plots generate/overwrite kar sakti hai. App ko chalane ke liye repository root se command chalayein, kyunki code relative file paths use karta hai.

## 9. Demo ka suggested order

1. Dashboard par 3 model families aur 30 features ka overview dikhayein.
2. Real-Time Scan mein Quick Scan samjha kar clearly batayein ki PCA inputs zero hain.
3. Advanced Scan mein feature inputs aur single-model result dikhayein.
4. Agar teeno saved models available hon, All Models ensemble aur per-model scores compare karein.
5. Batch Analysis mein compatible CSV upload karke preview, EDA, risk breakdown aur results CSV download dikhayein.
6. Train Your Model page par target selection aur RF/XGBoost evaluation screens ka short walkthrough karein.
7. Model Analytics mein pehle se generated plots dikhayein.

Demo se pehle `saved_models/` files aur `outputs/` plots check karein. Training zaroori ho to presentation se pehle `python main.py` chala kar output verify kar lein.

## 10. Presentation ke liye short speech

> “Mera project CardShield AI hai, ek Streamlit-based prototype jo credit-card transaction data ke fraud risk ko estimate karta hai. Dataset mein 284,807 transactions hain aur fraud examples 0.1727 percent ke aas-paas hain, isliye class imbalance ek central challenge hai. Training workflow Amount aur Time ko RobustScaler se scale karta hai, training data par SMOTE apply karta hai, aur LSTM, Random Forest aur XGBoost ko evaluate karta hai. Application single transaction scan, CSV batch analysis, visual analytics aur custom data par Random Forest/XGBoost training provide karti hai. Output probability aur teen risk tiers ke roop mein dikhaya jata hai. Yeh decision-support prototype hai, production payment blocker nahi; real deployment se pehle leakage-safe validation, compatible input schemas, calibrated thresholds aur production security controls zaroori honge.”

## 11. Possible viva questions

**SMOTE kyun use kiya?**  
Dataset mein fraud examples bahut kam hain. SMOTE training split mein minority-class ke synthetic samples banata hai, jisse model ko fraud patterns seekhne ke zyada examples milte hain. Test set ko original distribution par rehna chahiye.

**RobustScaler kyun?**  
Yeh median aur interquartile range ka use karta hai, isliye extreme values se standard scaling ke muqable kam prabhavit hota hai.

**Accuracy akeli kyun kaafi nahi?**  
Imbalanced data mein har transaction ko legitimate bolne par bhi accuracy bahut high aa sakti hai, jabki fraud detect hi na ho. Isliye precision, recall, F1, confusion matrix aur PR-AUC bhi dekhne chahiye.

**LSTM aur tree models ka role kya hai?**  
LSTM recurrent neural network model hai; Random Forest bagged decision trees aur XGBoost gradient-boosted trees use karta hai. Is implementation mein LSTM ko sequence length 1 milti hai, isliye woh transaction history model nahi kar raha.

**Ensemble kaise banta hai?**  
App mein selected available models ke fraud probabilities ka arithmetic mean liya jata hai, phir mean score ko risk tier diya jata hai.

**Kya system transaction block karta hai?**  
Nahi. App risk estimate aur UI mein suggested action dikhata hai; actual banking/payment system se integration nahi hai.

**Main next improvements kya hongi?**  
Scaler leakage fix karna, time-based/separate validation strategy use karna, threshold ko business costs ke hisaab se tune/calibrate karna, compatible feature schema validate karna, LSTM ke liye meaningful sequence data dena, aur secure deployment controls add karna.

