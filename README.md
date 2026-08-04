# ZeoXRDIndexing_AI - Intelligent XRD Indexing System for Zeolites

A deep learning-based X-ray diffraction (XRD) data indexing system for crystal structure analysis of zeolite materials.

## Project Overview

This project implements a complete end-to-end system, from generating simulated XRD patterns from CIF files to performing XRD peak indexing using deep learning models, and ultimately outputting crystallographic parameters. The system is divided into three main modules:

1. **Data Preparation Module** (`data_preparation/`) - CIF to XRD pattern conversion and peak extraction
2. **Phase_5 Model Module** (`phase5_model/`) - Crystal system classification and unit cell parameter regression
3. **Inference Module** (`inference/`) - Complete inference pipeline and Flask web application

## Directory Structure

```
ZeoXRDIndexing_GitHub/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── data_preparation/                  # Data preparation module
│   ├── scripts/
│   │   ├── cif_to_xrd_PCOD21.py      # CIF to XRD (single file)
│   │   ├── cif_to_xrd_PCOD21_batch.py # CIF to XRD (batch)
│   │   ├── cif_to_peaks_PCOD21.py     # CIF to peak table
│   │   └── cif_to_xrd_PCOD21_batch.md # Batch processing instructions
│   └── reference/
│       └── Table_S1_EG_SG_mapping.csv # EG-Space group mapping table
├── phase5_model/                      # Phase_5 model module
│   ├── src/                           # Model source code
│   │   ├── model.py                   # Main model definition
│   │   ├── regressors.py              # Regressor implementation
│   │   ├── data_loader.py             # Data loader
│   │   ├── losses.py                  # Loss functions
│   │   └── ...
│   ├── scripts/                       # Training and testing scripts
│   │   ├── train_classifier.py        # Classifier training
│   │   ├── train_Cubic_regressor.py   # Cubic system regressor
│   │   ├── train_Hexagonal_regressor.py
│   │   ├── train_Orthorhombic_regressor.py
│   │   ├── train_Tetragonal_regressor.py
│   │   ├── train_Triclinic_regressor.py
│   │   ├── train_Trigonal_regressor.py
│   │   ├── train_Monoclinic_regressor.py
│   │   └── evaluate.py                # Model evaluation
│   └── models/                        # Trained model weights
│       ├── best_classifier_final.pth
│       ├── best_regressors_final.pth
│       └── embedding_params.pth
└── inference/                         # Inference module
    ├── src/                           # Core inference code
    │   ├── pipeline.py                # Main inference pipeline
    │   ├── model_predictor.py         # Model predictor
    │   ├── peak_extraction.py         # Peak extraction
    │   ├── background.py              # Background subtraction
    │   ├── peak_profile.py            # Peak profile fitting
    │   ├── theoretical_peaks.py       # Theoretical peak calculation
    │   ├── hkl_assignment.py          # HKL index assignment
    │   ├── eg_sg_mapping.py           # EG-Space group mapping
    │   └── ...
    ├── config/
    │   └── eg_idx_to_eg_num.json      # EG index mapping configuration
    ├── webapp/                        # Flask web application
    │   ├── app.py                     # Flask application main program
    │   ├── templates/
    │   │   └── index.html             # Web interface template
    │   └── static/
    │       ├── style.css              # Stylesheet
    │       └── plotly.min.js          # Plotly chart library
    ├── examples/
    │   └── demo_pipeline.py           # Inference example script
    └── tests/                         # Test scripts
        ├── test_model_predictor.py
        ├── test_hkl_assignment.py
        └── test_theoretical_peaks.py
```

## Quick Start

### Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA (optional, for GPU acceleration)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### 1. Data Preparation

Generate XRD patterns and peak tables from CIF files:

```bash
# Single CIF file conversion
cd data_preparation/scripts
python cif_to_xrd_PCOD21.py --input path/to/cif --output path/to/output

# Batch conversion
python cif_to_xrd_PCOD21_batch.py --input_dir path/to/cifs --output_dir path/to/output

# Generate peak table
python cif_to_peaks_PCOD21.py --input path/to/cif --output path/to/peaks.csv
```

For detailed instructions, see [data_preparation/scripts/cif_to_xrd_PCOD21_batch.md](data_preparation/scripts/cif_to_xrd_PCOD21_batch.md)

### 2. Model Training

Train the crystal system classifier and unit cell parameter regressors:

```bash
cd phase5_model/scripts

# Train classifier
python train_classifier.py --data_path path/to/data --epochs 100

# Train specific crystal system regressor (example: cubic system)
python train_Cubic_regressor.py --data_path path/to/data --epochs 200
```

After training, model weights will be saved in the `phase5_model/models/` directory.

### 3. Model Inference

#### Command-line Inference

```bash
cd inference/examples
python demo_pipeline.py --input path/to/xrd_data.csv --output path/to/results
```

#### Flask Web Application

```bash
cd inference/webapp
python app.py
```

Then visit `http://localhost:5000` in your browser.

For detailed usage instructions, see [Flask_Web_App_Guide.md](Flask_Web_App_Guide.md)

## Core Features

### Data Preparation Module
- **CIF to XRD Conversion**: Generate simulated XRD patterns from CIF files using pymatgen
- **Peak Extraction**: Extract peak positions, intensities, and FWHM from XRD patterns
- **Batch Processing**: Support for large-scale CIF file batch conversion

### Phase_5 Model Module
- **Crystal System Classification**: 7 crystal system classification (Triclinic, Monoclinic, Orthorhombic, Tetragonal, Trigonal, Hexagonal, Cubic)
- **Unit Cell Parameter Regression**: Predict unit cell parameters (a, b, c, α, β, γ) for each crystal system
- **Physical Constraints**: Integrated crystallographic constraints to ensure predictions comply with physical laws

### Inference Module
- **Complete Pipeline**: End-to-end inference from XRD data to crystallographic parameters
- **Background Subtraction**: Automatic removal of XRD background noise
- **Peak Profile Fitting**: Peak shape fitting using Pseudo-Voigt function
- **Theoretical Peak Calculation**: Calculate theoretical diffraction peaks based on predicted unit cell parameters
- **HKL Index Assignment**: Assign Miller indices (h, k, l) to each peak
- **Space Group Mapping**: Map to space groups based on Extra-framework groups

## Datasets

The datasets used in this project include:
- **PCOD21**: Contains CIF files for 21,000+ zeolite structures
- **IZA**: Standard structures provided by the International Zeolite Association
- **aligned_peak_cif_complete_updated.csv**: Aligned peak-CIF complete dataset (~21MB)

## Model Performance

- **Classifier Accuracy**: ~95% (7 crystal systems)
- **Regressor R²**: >0.95 (most crystal systems)
- **Inference Speed**: <1 second per sample (CPU)

## Project Structure Note

This repository contains core code and models extracted from the main project `ZeoXRDIndexing_AI` for GitHub release. The main project includes complete training data, experiment logs, and reports.

## License

MIT License

## Contact

For questions or suggestions, please submit an Issue or contact the project maintainers.
