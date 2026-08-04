# Flask Web App User Guide

## Overview

The Flask web application provides a user-friendly interface for uploading XRD data and performing online crystal structure indexing analysis.

## Installation and Startup

### 1. Install Dependencies

```bash
pip install flask
pip install -r requirements.txt
```

### 2. Start the Application

```bash
cd inference/webapp
python app.py
```

The application will start at `http://localhost:5000`.

### 3. Access the Interface

Open `http://localhost:5000` in your browser.

## Features

### 1. Data Upload

- Supports CSV format XRD data file upload
- Data format requirements:
  - First column: 2θ angle (degrees)
  - Second column: Diffraction intensity
  - Optional: Peak positions, peak intensities, FWHM, etc.

### 2. Online Analysis

- **Crystal System Classification**: Automatically identify the crystal system of XRD data
- **Unit Cell Parameter Prediction**: Predict a, b, c, α, β, γ parameters
- **Peak Index Assignment**: Assign (h, k, l) indices to each diffraction peak
- **Theoretical Peak Calculation**: Calculate theoretical diffraction peak positions based on predicted parameters
- **Visualization Results**: Interactive charts displaying analysis results

### 3. Result Download

- Download complete analysis results (CSV format)
- Includes predicted unit cell parameters, HKL indices, theoretical peak positions, etc.

## Usage Workflow

### Step 1: Prepare Data

Prepare a CSV format XRD data file, example format:

```csv
two_theta,intensity
10.5,125.3
11.2,234.5
12.8,456.7
...
```

### Step 2: Upload Data

1. Click the "Choose File" button
2. Select the prepared CSV file
3. Click the "Start Analysis" button

### Step 3: View Results

After analysis is complete, the interface will display:

- **Crystal System**: Predicted crystal system type
- **Unit Cell Parameters**: a, b, c, α, β, γ values
- **Diffraction Pattern**: Comparison chart of experimental data and theoretical peaks
- **HKL Index Table**: Miller index assignment for each peak

### Step 4: Download Results

Click the "Download Results" button to save the complete analysis results.

## API Endpoints

### POST /api/analyze

Analyze XRD data

**Request Parameters:**
- `file`: XRD data file (CSV format)

**Response Example:**
```json
{
  "success": true,
  "crystal_system": "Cubic",
  "cell_params": {
    "a": 17.2,
    "b": 17.2,
    "c": 17.2,
    "alpha": 90.0,
    "beta": 90.0,
    "gamma": 90.0
  },
  "peaks": [
    {
      "two_theta": 10.5,
      "intensity": 125.3,
      "h": 1,
      "k": 1,
      "l": 0
    }
  ],
  "theoretical_peaks": [...]
}
```

### GET /api/download/<task_id>

Download analysis results

**Response:** CSV file

## Configuration Options

### Port Configuration

Modify the startup parameters in `app.py`:

```python
app.run(host='0.0.0.0', port=5000, debug=True)
```

### Model Path Configuration

Set model paths in `app.py`:

```python
MODEL_PATH = '../models/best_classifier_final.pth'
REGRESSOR_PATH = '../models/best_regressors_final.pth'
```

### Cache Configuration

Enable theoretical peak cache to improve performance:

```python
CACHE_ENABLED = True
CACHE_DIR = './cache'
```

## Troubleshooting

### Issue 1: Model Loading Failed

**Error Message:** `Model file not found`

**Solution:**
- Check if the model file exists in the `phase5_model/models/` directory
- Confirm the model path configuration is correct

### Issue 2: Invalid Data Format

**Error Message:** `Invalid data format`

**Solution:**
- Ensure the CSV file contains the correct column names (two_theta, intensity)
- Check that data is of numeric type
- Ensure there are no missing values

### Issue 3: Analysis Timeout

**Error Message:** `Analysis timeout`

**Solution:**
- Increase timeout configuration
- Optimize data preprocessing workflow
- Consider using GPU acceleration

### Issue 4: Out of Memory

**Error Message:** `Out of memory`

**Solution:**
- Reduce the amount of data processed in batch
- Optimize model loading approach
- Use a smaller model version

## Performance Optimization

### 1. Enable GPU Acceleration

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

### 2. Model Preloading

Preload models at application startup to avoid first-request latency:

```python
@app.before_first_request
def load_models():
    global model, regressor
    model = load_classifier()
    regressor = load_regressor()
```

### 3. Result Caching

Cache analysis results for common XRD data:

```python
from flask_caching import Cache
cache = Cache(app, config={'CACHE_TYPE': 'simple'})
```

## Deployment Recommendations

### Development Environment

```bash
python app.py
```

### Production Environment

Deploy using Gunicorn:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker Deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.8-slim

WORKDIR /app
COPY . .

RUN pip install -r requirements.txt

EXPOSE 5000
CMD ["python", "app.py"]
```

Build and run:

```bash
docker build -t zeoxrd-webapp .
docker run -p 5000:5000 zeoxrd-webapp
```

## Security Recommendations

1. **File Upload Limits**: Restrict upload file size (default 10MB)
2. **Input Validation**: Validate the format and content of uploaded files
3. **Error Handling**: Avoid exposing sensitive error information
4. **HTTPS**: Enable HTTPS in production environment
5. **Access Control**: Add authentication as needed

## Extended Features

### Batch Processing

Support uploading multiple files simultaneously for batch analysis:

```python
@app.route('/api/batch_analyze', methods=['POST'])
def batch_analyze():
    files = request.files.getlist('files')
    results = []
    for file in files:
        result = analyze_single(file)
        results.append(result)
    return jsonify(results)
```

### History Records

Save user analysis history:

```python
from flask_sqlalchemy import SQLAlchemy
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///history.db'
db = SQLAlchemy(app)
```

### User Authentication

Add user login functionality:

```python
from flask_login import LoginManager
login_manager = LoginManager()
login_manager.init_app(app)
```

## Contact

For questions or suggestions, please contact the project maintainers.
