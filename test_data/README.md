# Test Data

This directory contains sample XRD data files for testing the inference pipeline.

## Files

| File | Material | Crystal System | Description |
|------|----------|----------------|-------------|
| `ABW_xrd.xyd` | ABW zeolite | Orthorhombic | Simulated XRD pattern |
| `ACO_xrd.xyd` | ACO zeolite | Cubic | Simulated XRD pattern |
| `CHA_xrd.xyd` | CHA zeolite | Trigonal | Simulated XRD pattern |
| `FAU_xrd.xyd` | FAU zeolite | Cubic | Simulated XRD pattern |
| `LTA_xrd.xyd` | LTA zeolite | Cubic | Simulated XRD pattern |

## File Format

Each `.xyd` file contains XRD diffraction data in the following format:
- **Column 1**: 2θ angle (degrees)
- **Column 2**: Diffraction intensity (arbitrary units)
- **Separator**: Space or comma
- **Encoding**: UTF-8

Example:
```
10.0 125.3
10.5 234.5
11.0 456.7
...
```

## Usage

### Command-line Inference

```bash
cd inference/examples
python demo_pipeline.py ../../test_data/ABW_xrd.xyd --output_dir outputs
```

### Batch Processing

```bash
cd inference/examples
python demo_pipeline.py ../../test_data/ --output_dir outputs --summary_csv results.csv
```

### Flask Web App

1. Start the Flask app:
   ```bash
   cd inference/webapp
   python app.py
   ```

2. Upload any `.xyd` file from this directory through the web interface.

## Data Source

These XRD patterns were simulated from IZA (International Zeolite Association) crystal structures using pymatgen with Cu Kα₁ radiation (λ = 1.54056 Å).

## Notes

- All files contain data in the 2θ range of approximately 5°–90°
- Peak intensities are normalized
- These are simulated (ideal) patterns; real experimental data may require additional preprocessing
