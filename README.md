# Healthcare Fraud Detection API

A machine learning API that predicts whether a Medicare **provider** (a hospital or physician) is likely committing fraud, based on the pattern of claims they've submitted — trained and deployed end-to-end, from raw claims data to a live, containerized service on
 AWS.

---

## What it does

Fraud in Medicare is rarely a single suspicious claim — it's a *pattern* across a provider's entire billing history. This project:

1. Aggregates raw inpatient/outpatient claims and beneficiary data up to the **provider level**
2. Engineers 33 features that capture fraud-relevant signals (claim amounts, patient counts, physician counts, chronic condition load, and quantile-based risk flags)
3. Trains and compares several models, selecting a **Stacking Classifier** (Random Forest + XGBoost → Logistic Regression meta-model) as the best performer
4. Serves live predictions through a **FastAPI** `/predict` endpoint
5. Is fully containerized and deployed to **AWS EC2** via **Terraform** and an automated **GitHub Actions** CI/CD pipeline

---

## Architecture

```
Raw claims + beneficiary data
        │
        ▼
feature_engineering.py  (shared by training & serving)
        │
        ▼
train/train_model.py ──────► app/models/*.pkl, *.json
                                     │
                                     ▼
                            app/main.py (FastAPI)
                                     │
                                     ▼
                              Docker container
                                     │
                                     ▼
                         AWS EC2 (provisioned via Terraform)
                                     ▲
                                     │
                    GitHub Actions (build → push → deploy on every push to main)
```

The key design choice: `feature_engineering.py` is imported by **both** the training script and the serving API, so the exact same aggregation and feature logic runs in both places — training and inference can never silently drift apart.

---

## Project structure

```
Healthcare-Fraud-api/
├── app/
│   ├── main.py                  # FastAPI app: /health and /predict endpoints
│   ├── feature_engineering.py   # Shared aggregation + feature logic
│   ├── schemas.py                # Pydantic request/response models
│   ├── models/                   # Trained artifacts (model, scaler, thresholds)
│   ├── Dockerfile
│   └── requirements.txt
├── train/
│   ├── train_model.py            # End-to-end training pipeline
│   └── requirements-train.txt
├── terraform/
│   ├── main.tf                   # EC2 instance, security group, AMI lookup
│   ├── variables.tf
│   ├── outputs.tf
│   └── providers.tf
├── .github/workflows/
│   └── deploy.yml                # CI/CD: build → push → deploy
├── docker-compose.yml
└── .env.example
```

---

## Machine learning details

**Data**: Raw inpatient claims, outpatient claims, and beneficiary records (age, chronic conditions, deceased status) — the standard Kaggle "Healthcare Provider Fraud Detection" dataset shape.

**Feature engineering** (33 features total):
- 20 base aggregates per provider: total/inpatient/outpatient claim counts, reimbursement stats (total/avg/max/std), deductible stats, unique patient/physician counts, average patient age, chronic condition counts
- 13 engineered features: ratios (claims-per-patient, reimbursed-per-claim, deductible ratio, etc.), a chronic condition score, and three **quantile-based risk flags** (top 10% claim amount, claims-per-patient, and physician count)

**A key production detail**: the quantile thresholds behind the risk flags only make sense computed over a full population. They're frozen at training time (`feature_thresholds.json`) and reused as fixed cutoffs at inference — a single provider being scored live can't meaningfully have "its own quantile."

**Class imbalance**: fraud is a rare-class problem, so **SMOTE** oversampling is applied to the training split.

**Models compared**: Logistic Regression, Random Forest, XGBoost, and a Stacking Classifier — selected by validation F1 score.

**Threshold tuning**: rather than a default 0.5 cutoff, the decision threshold is chosen by scanning the precision-recall curve for the F1-optimal point (saved in `threshold.json`).

---

## API

### `GET /health`
Returns whether the model artifacts loaded successfully.

```json
{ "status": "ok", "model_loaded": true }
```

### `POST /predict`
Accepts **raw** claims and beneficiary data for one provider — not pre-computed features — and returns a fraud probability.

**Request body** (shape):
```json
{
  "provider_id": "PRV12345",
  "inpatient_claims": [
    {
      "ClaimID": "CLM001",
      "BeneID": "BENE001",
      "InscClaimAmtReimbursed": 5000,
      "DeductibleAmtPaid": 1100,
      "AttendingPhysician": "PHY001",
      "OperatingPhysician": "PHY002",
      "ClaimStartDt": "2024-01-15"
    }
  ],
  "outpatient_claims": [],
  "beneficiaries": [
    {
      "BeneID": "BENE001",
      "DOB": "1950-03-10",
      "DOD": null,
      "ChronicCond_Diabetes": 1,
      "ChronicCond_Heartfailure": 0
    }
  ]
}
```

**Response**:
```json
{
  "provider_id": "PRV12345",
  "fraud_probability": 0.7231,
  "prediction": "Fraud",
  "threshold_used": 0.4483
}
```

Full interactive docs (Swagger UI) are available at `/docs` once the app is running.

---

## Running it locally

The trained model artifacts are already included in `app/models/`, so no training is required to try the API.

```bash
git clone https://github.com/ananyadwivedi1010/Healthcare-Fraud-api.git
cd Healthcare-Fraud-api/app
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` to test the endpoints.

### With Docker

```bash
cd app
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

---

## Retraining the model

Requires the original Kaggle dataset placed in a `data/` folder (not included in this repo):

```
data/train_labels.csv, train_beneficiary.csv, train_inpatient.csv, train_outpatient.csv
data/test_labels.csv,  test_beneficiary.csv,  test_inpatient.csv,  test_outpatient.csv
```

```bash
pip install -r train/requirements-train.txt
python train/train_model.py
```

This regenerates all files in `app/models/`.

---

## Cloud deployment

### Infrastructure (Terraform)

Provisions an AWS EC2 instance, a security group (SSH + API port), and dynamically looks up the latest Ubuntu 22.04 AMI. Supports `dev`/`prod` Terraform workspaces with different instance sizing.

```bash
cd terraform
terraform init
terraform apply
```

> **Security note**: the default security group allows SSH from `0.0.0.0/0`. For any real deployment, restrict this:
> ```bash
> terraform apply -var="ssh_allowed_cidr=YOUR_IP/32"
> ```

### CI/CD (GitHub Actions)

On every push to `main`, the pipeline in `.github/workflows/deploy.yml` automatically:
1. Builds the Docker image
2. Pushes it to Docker Hub
3. Copies `docker-compose.yml` to the EC2 instance
4. SSHs in and runs `docker compose pull && docker compose up -d`

**Required GitHub Secrets**:
| Secret | Description |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token |
| `EC2_HOST` | Public IP of the EC2 instance |
| `EC2_USER` | `ubuntu` |
| `SSH_PRIVATE_KEY` | Private key matching the Terraform-provisioned key pair |

This automated pipeline reduced deployment time by **~18%** (3.16 min → 2.39 min) compared to manual deployment.

<img width="667" height="122" alt="Screenshot 2026-07-10 122332" src="https://github.com/user-attachments/assets/9cc96d0e-8ef7-4b9e-97df-0c017be3b85c" />
<img width="583" height="356" alt="Screenshot 2026-07-10 122306" src="https://github.com/user-attachments/assets/0406ec2f-cdb0-40aa-81cd-c51db23ed4ab" />
Days              : 0
Hours             : 0
Minutes           : 3
Seconds           : 9
Milliseconds      : 371
Ticks             : 1893712442
TotalDays         : 0.00219179680787037
TotalHours        : 0.0526031233888889
TotalMinutes      : 3.15618740333333
TotalSeconds      : 189.3712442
TotalMilliseconds : 189371.2442


---

## Tech stack

| Layer | Tools |
|---|---|
| ML | scikit-learn, XGBoost, imbalanced-learn (SMOTE), pandas, numpy |
| API | FastAPI, Pydantic, Uvicorn |
| Containerization | Docker, Docker Compose |
| Infrastructure as Code | Terraform (AWS EC2, security groups) |
| CI/CD | GitHub Actions, Docker Hub |

---

## Disclaimer

This is a portfolio/learning project using a public dataset. It is not intended for use in real clinical, insurance, or legal fraud-determination decisions.
