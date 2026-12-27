# Research Paper Classification using Graph Convolutional Networks

A deep learning project that uses Graph Convolutional Networks (GCNs) to classify research papers based on their content and citation relationships.

The project uses the Cora citation network to train a GCN model with PyTorch, exports the trained model to ONNX, and uses ONNX Runtime for inference. A FastAPI backend connects the model to a web interface, allowing users to interact with the classification system.

## Features

- **Graph-Based Classification** – Uses both paper features and citation relationships for prediction.
- **GCN Implementation** – Builds and trains a Graph Convolutional Network using PyTorch.
- **Cora Dataset** – Works with a benchmark citation network containing seven research categories.
- **Model Export** – Converts the trained PyTorch model into ONNX format.
- **ONNX Runtime** – Runs predictions using the exported model.
- **FastAPI Backend** – Exposes model inference through API endpoints.
- **Web Interface** – Provides a frontend for interacting with the classifier.
- **Jupyter Notebook** – Includes the model development and experimentation workflow.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | GCN implementation and training |
| Cora Dataset | Research paper citation network |
| ONNX | Model export |
| ONNX Runtime | Model inference |
| FastAPI | Backend API |
| Jupyter Notebook | Model experimentation |
| HTML, CSS, JavaScript | Web interface |

## Dataset

The project uses the **Cora citation network**, a commonly used benchmark dataset for graph-based machine learning.

The dataset represents research papers as nodes and their citation relationships as edges.

| Component | Description |
|---|---|
| Nodes | Research papers |
| Edges | Citation relationships |
| Node Features | Numerical representations of papers |
| Labels | Research topic categories |
| Objective | Predict a paper's research topic using its features and graph connections |

### Classification Categories

The model predicts one of seven research topics:

1. Case-Based
2. Genetic Algorithms
3. Neural Networks
4. Probabilistic Methods
5. Reinforcement Learning
6. Rule Learning
7. Theory

## System Architecture

The application separates model development, model deployment, and inference. PyTorch is used to train the GCN, while ONNX Runtime handles predictions in the deployed application.

```mermaid
flowchart TB
    U["User"] --> UI["Web Interface"]
    UI --> API["FastAPI Backend"]

    API --> OR["ONNX Runtime"]
    OR --> MODEL["Exported GCN Model"]
    MODEL --> P["Topic Prediction"]

    P --> API
    API --> UI

    NB["Jupyter Notebook"] --> PT["PyTorch GCN"]
    PT --> TRAIN["Trained Model"]
    TRAIN --> EXPORT["ONNX Export"]
    EXPORT --> MODEL
```

## Model Training Pipeline

The GCN learns from both the feature vectors of research papers and the relationships between papers in the citation network.

```mermaid
flowchart TD
    A["Cora Dataset"] --> B["Data Loading"]
    B --> C["Preprocessing"]

    C --> D["Node Features"]
    C --> E["Citation Graph"]

    D --> F["Graph Convolutional Network"]
    E --> F

    F --> G["Model Training"]
    G --> H["Validation and Evaluation"]
    H --> I["Trained GCN Model"]
    I --> J["Export to ONNX"]
    J --> K["simple_gcn_cora.onnx"]
```

## Model Inference Pipeline

After training and exporting the model, the application uses ONNX Runtime to perform predictions through the FastAPI backend.

```mermaid
flowchart TD
    A["User Input"] --> B["Web Interface"]
    B --> C["FastAPI Endpoint"]

    C --> D["Prepare Input Features"]
    D --> E["ONNX Runtime"]

    E --> F["Load Exported GCN"]
    F --> G["Generate Predictions"]

    G --> H["Map Prediction to Topic"]
    H --> I["Return API Response"]
    I --> B
    B --> J["Display Predicted Research Topic"]
```

## How It Works

1. **Dataset Preparation:** Load the Cora dataset and prepare paper features, labels, and citation relationships.
2. **Graph Construction:** Represent papers as nodes and citations as edges.
3. **Model Training:** Train a Graph Convolutional Network using PyTorch.
4. **Model Evaluation:** Evaluate the trained model on the classification task.
5. **Model Export:** Export the trained GCN to ONNX format.
6. **Inference:** Load the exported model using ONNX Runtime.
7. **API Integration:** Use FastAPI to expose the prediction functionality.
8. **Frontend Integration:** Display classification results through the web interface.

## Project Structure

```text
CORA-PROJECT/
│
├── static/
│   └── Frontend assets
│
├── anaconda_projects/
│   └── db/
│
├── .ipynb_checkpoints/
│
├── gcn_1.ipynb              # GCN development and training
├── main.py                  # FastAPI application
├── cora_data.npz            # Cora dataset
├── simple_gcn_cora.onnx     # Exported GCN model
├── simple_gcn_cora.onnx.data
├── requirements.txt         # Python dependencies
└── README.md
```

## Deployment

The application was deployed using **Render**.

The free-tier resource and bandwidth limitations affected the application's performance, particularly during inference. Running the project locally provides an alternative for testing the web interface and API without depending on the hosted deployment.

## Run Locally

### Prerequisites

- Python 3.10 or compatible version
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/snape0931/CORA-PROJECT.git
cd CORA-PROJECT
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the FastAPI Server
