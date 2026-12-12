# Machine Learning Classification of Wigner Functions

Code for my **Bachelor's thesis in Physics** (University of Milan, 2025).

The **Wigner function** is a quasi-probability distribution that fully describes a quantum state in phase space,
and it is what quantum state tomography reconstructs from measurements. This project asks:
**can a machine-learning model look at an image of a Wigner function and tell which states it is made of?**

I generate the data from scratch, train three kinds of classifiers, and test how well they hold up
when the images are corrupted by noise or by decoherence.

## 🔬 The problem

- **States:** random superpositions of Fock states |0⟩ … |n_max⟩, with coefficients drawn from the Haar measure (via random unitaries).
- **Classes:** 10 families, n_max = 1 … 10. The task is to predict n_max from the image (10-class classification).
- **Data:** 1,500 states per family, Wigner functions computed with QuTiP on phase-space grids of 10×10 up to 100×100 pixels.
- **Robustness tests:**
  - *Gaussian noise* on the phase-space grid, for increasing standard deviations;
  - *Mixed states*: the original state mixed with the vacuum, for increasing vacuum fractions, as a first-order model of decoherence.

## 🧠 Models

| Model | Library | Notes |
|---|---|---|
| Multilayer Perceptron (MLP) | scikit-learn | Grid search (activation, learning rate, batch size), 5-fold CV, early stopping |
| Convolutional Neural Network (2D CNN) | PyTorch | Grid search (activation, learning rate, batch size, filters, kernel size), 5-fold CV, early stopping |
| Random Forest | scikit-learn | Grid search (depth, max features, split criterion), 5-fold CV |

## 📁 Code organisation

| File | Purpose |
|---|---|
| `dataset_wigner_pulito.py` | Builds the clean dataset: Wigner matrices (`.npy`), images (`.png`) and Fock coefficients (`.txt`) |
| `Analisi_coefficienti_statiHaar.py` | Checks the Haar-random coefficients: ⟨\|c_n\|²⟩ ≈ 1/(N+1) for each family |
| `dataset_wigner_noisy_grid.py` | Test sets with Gaussian noise on the phase-space grid |
| `dataset_mixed.py` | Test sets of states mixed with the vacuum |
| `MLP_Search.py`, `CNN_Search.py`, `RandomForest_Search.py` | Hyperparameter search, training, validation and test of each model; the best model is saved |
| `Test<Model>gaussnoisey.py` | Tests the saved models on the noisy datasets |
| `Test<Model>mixnoisey.py` | Tests the saved models on the mixed-state datasets |

## ⚙️ How to run

```bash
pip install numpy matplotlib qutip scikit-learn torch tqdm joblib

python dataset_wigner_pulito.py        # 1. generate the clean dataset (folder dataset_wigner/)
python CNN_Search.py                   # 2. train a model (also MLP_Search.py, RandomForest_Search.py)
python dataset_wigner_noisy_grid.py    # 3. generate the noisy test sets
python dataset_mixed.py                #    and the mixed-state test sets
python TestCNNgaussnoisey.py           # 4. evaluate robustness (likewise for the other models)
```

Parameters such as image resolution, number of samples and number of families are set at the top of each script.

## 🛠️ Stack

Python · QuTiP · NumPy · PyTorch · scikit-learn · Matplotlib
