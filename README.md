# Daneel — Computational Astrophysics 2026–27

A teaching package for modelling exoplanet transits and building detection
pipelines. The repository contains the course example code, a runnable CLI,
and Sphinx documentation.

Documentation: <https://tiziano1590.github.io/comp_astro_26/>.

## Installation

### Prerequisites

- Python >= 3.10

### Install from source

```bash
git clone https://github.com/tiziano1590/comp_astro_26.git
cd comp_astro_26
pip install .
```

### Development installation

```bash
pip install -e '.[dev,docs]'
```

## Usage

After installation, you can run daneel from the command line:

### Transit
```bash
daneel -i <input_file> --transit [--output lightcurve.png] [-s]
```

### Detection (methods: Random Forest or Convolutional Neural Network)
```bash
daneel -i <input_file> --detect ['rf','cnn']
```
WARNING: this function cannot be called without specifying the preferred method.

### Generative Adversarial Network
```bash
daneel -i <input_file> --dream
```

In the current version of the package only the transit and detection models are implemented; stay tuned for future versions.

### Command-line options (and optional commands)

- `-i, --input`: Input parameter file (required)
- `-t, --transit`: Generate a transit light curve from the YAML input
- `-d, --detect`: Train of a model to detect transit of exoplanets. Supported methods:
    - `rf`: Random Forest classifier
    - `cnn`: Convolutional Neural Network classifier
- `-a, --atmosphere`: Reserved for the course atmosphere exercise
- `-o, --output`: Output path for the transit plot (default: `lc.png`)
- `-s, --show`: Display the light curve instead of only saving it (--transit only)
    - `est`: Print an estimate of the depth of the transit
- `--dream`: Generate synthetic lightcurves using the Generative Adversarial Network

### Examples

```bash
# Run exoplanet detection
daneel -i examples/params.yaml --transit --output lightcurve.png

# Run exoplanet detection with displayed light curve
daneel -i examples/params.yaml --transit --output lightcurve.png --show

# Run exoplanet detection and give estimate of the flux at transit
daneel -i examples/params.yaml --transit -o lightcurve.png --show est

# Train Random Forest classifier and evaluate its statistics
daneel -i examples/params.yaml --detect rf

# Train Convolutional Neural Network and evaluate its statistics
daneel -i examples/params.yaml --detect cnn

# Run generation of synthetic lightcurves with GAN
danneel -i examples/params.yaml --dream

# Run atmospheric characterization
daneel -i examples/params.yaml --detect

# Run both detection and atmospheric analysis
daneel -i examples/params.yaml --atmosphere
```

## Input File Format

The package daneel requires an input parameter file (YAML format) containing the necessary parameters for the analysis. From these parameters it returns several outputs like transit, detection and atmosphere analysis.

## Outputs

### Transit (--transit)
- transit of a planet saved in a png file (_lc.png_ or --output name)

### Detection with Random Forest (--detect rf)
- statistic of the classifier (_classifier_statistics.txt_)
- confusion matrix of the test (_confusion_matrix_rf.png_)
- precision-recall curve (_pr_curve_rf.png_)
- histogram of the probabilities for planets and non-planets (_probability_hist_RF.png_)
- optimal threshold for the model (_rf_optimal_threshold.npy_)
- the area under the ROC curve (_roc_curve_rf.png_)
- trained model (_tess_rf_model.joblib_)

### Detection with Convolutional Neural Network (--detect cnn)
- best trained model (_best_model_final.keras_)
- confusion matrix of the test (_confusion_matrix_final.png_)
- optimal threshold of the model (_optimal_threshold.npy_)
- a plot with predicted vs true planets and non-planets (_sample_light_predictions.png_)
- last trained model (_tess_model_final.keras_)
- plots containing: Loss, Accuracy, AUC and Recall vs Epoch (_training_history_final.png_)

### GAN (--dream)
- set of synthetic lightcurves saved in a png file (_synthetic_light_curves.png_)

## Development

Run the test suite and style checks with:

```bash
pytest
ruff check .
```

Build the documentation with `make -C docs html`.

## License

This project is licensed under the GNU General Public License v3.0.

## Author

Tiziano Zingales (tiziano.zingales@unipd.it)
