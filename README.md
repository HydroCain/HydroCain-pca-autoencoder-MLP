# PCA autoencoder

I originally thought that, since PCA has its own encoder and decoder, we could weave that into a traditional MLP AE to give it some inductive bias of how to reconstruct data more accurately, boosted by the variability.

[Experiment notebook](experiment.ipynb) · 12 coordinates · 64 ReLU units · NumPy

## Fashion-MNIST

![Six Fashion-MNIST test images above the ordinary PCA, PCA start and random start reconstructions](results/fashion-fixed/reconstructions.png)

| Saved test results | Mean squared error per pixel |
| --- | ---: |
| Ordinary PCA | 0.022718 |
| PCA start with correction | 0.018981 |
| Random start with correction | 0.032539 |

The original notebook ran the test cells before the last training cell. These [saved scores](results/fashion-fixed/test_mse.csv) and the [later validation curve](results/fashion-saved/validation.png) may come from different runs. [Execution order](results/fashion-fixed/run-notes.txt)


## Digits

Test MSE on 360 held-out images after 80 epochs with seed 42. All four runs train the nonlinear correction. Ordinary PCA gives 0.016184.

| Linear weights trained | PCA start | Random start |
| --- | ---: | ---: |
| Neither | 0.012487 | 0.028963 |
| Decoder only | 0.012251 | 0.028797 |
| Encoder only | 0.012094 | 0.014747 |
| Both | 0.011811 | 0.014010 |

[Full comparison](results/digits-comparison.csv) · [Fixed weights example](results/digits-fixed/reconstructions.png) · [Run settings](results/digits-fixed/settings.json)

We can see that letting PCA introduce this "direction" to the MLP lets it begin at a lower MSE. Moreover, its actual test results also triumph over those of a regular MLP. 

## To run it

Install the dependencies with `python -m pip install -r requirements.txt`. Open [experiment.ipynb](experiment.ipynb) in Jupyter or VS Code using that Python environment.

Choose `"fashion"`, `"mnist"` or `"digits"` in the first code cell. The first two download from OpenML on first use. Digits is included with scikit-learn.

Set `train_encoder` and `train_linear_decoder` independently. Both default to `False`. Restart the kernel and run all cells. The last cell saves two plots, two CSV files and the settings in a folder such as `results/fashion-fixed/`. Repeating a dataset and switch combination replaces its files.
