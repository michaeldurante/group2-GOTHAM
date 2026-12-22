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

### Transit (create a lightcurve with Batman)
```bash
daneel -i <input_file> --transit ['show'|'est'] [--output lightcurve.png]
```

### Detection (classifiers: Random Forest or Convolutional Neural Network)
```bash
daneel -i <input_file> --detect {'rf'|'cnn'}
```

### Generative Adversarial Network (produce synthetic lightcurves)
```bash
daneel -i <input_file> --dream [--output synthetic_light_curves.png]
```

### Atmospheric characterisation (modeling and retrieving with Taurex)
```bash
daneel -i <input_file> -a {model|retrieve} [--output transmission_spectrum.png]
```
Supported temperature profile:
- Isothermal
- Guillot2010

### Command-line options (and optional commands)

- `-i, --input`: Input parameter file (required)
- `-t, --transit`: Generate a transit light curve from the YAML input
    - `show`: Open a window that displays the lightcurve
    - `est`: As `show`, but also gives a quick estimate of the transit depth
- `-d, --detect`: Train of a model to detect transit of exoplanets. Supported methods:
    - `rf`: Random Forest classifier
    - `cnn`: Convolutional Neural Network classifier
- `--dream`: Generate set of  synthetic lightcurves using the Generative Adversarial Network
- `-a, --atmosphere`: Characterisation of the atmosphere of a planet
    - `model`: Generate a transmission spectrum given physical parameters
    - `retrieve`: Retrieve the physical parameters from a transmission spectrum
- `-o, --output`: Name of the output png file. Uses for different tasks:
    - `--transit`: Batman generated lightcurve (default: *lightcurve.png*)
    - `--dream`: GAN generated lightcurves (default: *synthetic_light_curves.png*)
    - `-a model`: Save the binned model only if `--output` is given
    - `-a retrieve`: Save the model shown over the original spectrum (default _spectrum_retrieved.png_)

### Examples

```bash
# Run exoplanet detection
daneel -i yaml_parameters/params.yaml --transit --output lightcurve.png

# Run exoplanet detection with displayed light curve
daneel -i yaml_parameters/params.yaml --transit show --output lc_with_plot.png

# Run exoplanet detection and give quick estimate of the flux at transit
daneel -i yaml_parameters/params.yaml --transit est -o lc_with_plot_estimate.png

# Train Random Forest classifier and evaluate its statistics
daneel -i yaml_parameters/params.yaml --detect rf

# Train Convolutional Neural Network and evaluate its statistics
daneel -i yaml_parameters/params.yaml --detect cnn

# Run generation of synthetic lightcurves with GAN
danneel -i yaml_parameters/params.yaml --dream -o synthetic_lc.png

# Run atmospheric characterization, generation of a transmission spectrum
daneel -i yaml_parameters/params.yaml --atmosphere model

# Run atmospheric characterization, generation and saving of the model
daneel -i yaml_parameters/params.yaml --atmosphere model -o binned_model.png

# Run atmospheric characterization, retrieve planet parameters
daneel -i yaml_parameters/params.yaml --atmosphere retrieve -o spectrum.png
```

## Input File Format

The package daneel requires an input parameter file (YAML format) containing the necessary parameters for the analysis. From these parameters it returns several outputs like transit, detection and atmosphere analysis.

Yaml file can be positioned everywhere in the repository folder; but if any path needs to be provided by a key in the yaml parameter, place the yaml file inside the `yaml_parameters` folder and use a relative path to the needed file with respect to the repository folder, the class Parameters will create an absolute path not depending on the user.

TLDR: we suggest using the yaml files in the `yaml_parameters` folder as templates to avoid any problem.

## Outputs

### Transit (--transit)
- transit of a planet saved in a png file (_lightcurve.png_ or provided with `--output`)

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
- set of synthetic lightcurves saved in a png file (_synthetic_light_curves.png_  or provided with `--output`)
- TODO: save generator, discriminator of the model and the data of the generated lightcurves

### Atmosphere model (-a model)
- file containing the generated transmission spectrum (_forward_spectrum.dat_)
- plot of the generated transmission spectrum, only if `--output` is provided (_name_provided_in_the_output.png_)

### Atmosphere model (-a retrieve)
- file containing: wavelength, original spectrum, errors, retrieved model (_retrieved_model.dat_)
- plot of the retrieved transmission spectrum imposed over the original one (_spectrum_retrieved.png_ or provided with --output)
- corner plot with prior comparison (_corner_plot.png_)
- posteriors of the parameters for further analysis (_posteriors.npz_)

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
