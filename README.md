# TreeRNN Neuron Classifier

This repository contains the TreeRNN implementation used for morphology-based neuron type classification on neuPrint optic-lobe SWC skeletons.

## Main files

- `train_optic_lobe_tree_single.py`: TreeRNN training and evaluation script.
- `modal_train_tree_full_single.py`: Modal GPU launcher for running the final TreeRNN experiments.
- `modal_zip_tree_results.py`: Utility script for zipping final metrics from the Modal volume.

## Data expected

The scripts expect:

- `neuprint_optic_lobe_neurons.csv`
- `neuprint_synapse_positions.csv`
- `neuPrint_optic_lobe_data/skeletons/*.swc`

The full skeleton dataset is not included because it is large.

## Final TreeRNN experiments

Final reported experiments used:

- 5,000-neuron stratified subset
- 38 neuron classes
- 4,050 train / 450 validation / 500 test split
- 512 maximum sampled nodes per neuron
- 20 epochs
- shape-only and shape+position variants using the same split

## Results

Final metrics can be downloaded from the Modal volume using:

```bash
modal run modal_zip_tree_results.py
modal volume get tree-rnn-results /teammate_tree_rnn_results.zip ./teammate_tree_rnn_results.zip
