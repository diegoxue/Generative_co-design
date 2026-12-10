Overview
This repository contains Python scripts for training Conditional Variational Autoencoder (CVAE) models to generate and screen alloy composition and factory process parameters. The core goal is to leverage CVAE's generative capabilities to produce feasible alloy parameters (e.g., elemental composition, process conditions) while enforcing domain-specific constraints, and further screen generated parameters using machine learning-based regression models (e.g., XGBoost).

Two main scripts are provided:
CVAELabCompositionGenerate.py: Focuses on CVAE training for alloy composition generation with sum constraints and custom loss functions.
CVAEScreenFactoryProcessGenerate.py: Trains a CVAE for factory process parameter generation and integrates a screening module using XGBoost to predict alloy properties from generated parameters.

Dependencies
Ensure the following Python libraries are installed (tested with Python 3.7+):
torch >= 1.8.0
numpy >= 1.21.0
pandas >= 1.3.0
scikit-learn >= 0.24.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
scipy >= 1.7.0
xgboost >= 1.4.0
opencv-python (cv2) # Note: Imported but not actively used in core logic

Install dependencies via pip:
pip install torch numpy pandas scikit-learn matplotlib seaborn scipy xgboost opencv-python

How to Use
Step 1: Configure Paths
Update the following paths in both scripts to match your local environment:
# Example path configurations
root = 'E://CVAE_optim//model_CVAE//'  # Directory to save trained models
file_path = 'TNCH_dataset_lab.xlsx'    # Path to input Excel data
output_path = 'E://CVAE_optim//result0102//generated_parameters_1000_10.csv'  # Output for generated parameters

Step 2: Train the CVAE Model
Run the script directly to start training:
python CVAELabCompositionGenerate.py
# OR
python CVAEScreenFactoryProcessGenerate.py

Step 3: Generate Parameters

Step 4: Screen Generated Parameters (Process Script Only)

Notes
Reproducibility: Random seeds are fixed (e.g., same_seeds(1)/same_seeds(42)) to ensure reproducible results.
Hardware: The scripts use CUDA if available (fallback to CPU). For large datasets, GPU acceleration is recommended.
Constraints: Custom constraints (e.g., sum of elements, discrete steps) are hard-coded—modify constant_sum_constraint (composition script) or discretize (both scripts) to adapt to your domain requirements.
Hyperparameter Tuning: Adjust learning rate, batch size, and KL divergence weight (in loss_fn) to optimize reconstruction quality and generative diversity.
Data Compatibility: Ensure input Excel files follow the same structure (header rows skipped, parameters first, performance metrics later) as the example datasets.

License
This project is for research purposes only. For commercial use, please contact the author.



