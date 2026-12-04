# Road Surface Classification on Unseen Vehicles with Self-Supervised Learning

Can a model tell **asphalt, cobblestone and dirt** apart from vibration and speed data, on a vehicle it has never seen?

M.S. Computer Engineering graduate project, California State University, Northridge, by Sahithi Singi Reddy.

## Highlights

- **87.04% accuracy and 85.11% macro-F1** on unseen vehicles (SimCLR-pretrained CNN, all labels)
- Leave-one-vehicle-out testing: the test vehicle is never used in training
- Four models compared over 3 vehicles, 3 seeds, 90 classifiers
- Matched pretrained vs. from-scratch CNN at 1%, 5%, 10% and 100% labels

## Results (all labels, mean over three unseen vehicles)

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| Random Forest | 84.83 | 82.80 |
| CNN-LSTM | 85.99 | 83.89 |
| Scratch CNN | 85.34 | 83.09 |
| SimCLR CNN | 87.04 | 85.11 |

## What we learned

- SimCLR did **not** help with few labels: it trailed the scratch CNN by 5.30, 2.55 and 0.45 macro-F1 points at 1%, 5% and 10%.
- Its full-label gain (+2.01 points) is small compared with the variation between vehicles.
- Asphalt is recognised almost perfectly; most errors are between cobblestone and dirt.

## Method

1. Data: [PVS dataset](https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets), 9 recordings, 3 vehicles, left dashboard sensor
2. Inputs: 3-axis acceleration, 3-axis angular velocity and speed
3. 40 Hz low-pass filter on inertial channels, 3-second windows with 50% overlap (6,589 labelled)
4. SimCLR pretraining (jitter, scaling, time shift, masking), then fine-tuning

## How to run

1. Open `PVS_Road_Surface_SSL_Kaggle_training_final.ipynb` in Kaggle.
2. Attach the PVS dataset and select a GPU.
3. Run all cells from top to bottom.

Recorded model training time was about 22 minutes on a Tesla T4 (excluding preprocessing and evaluation).

## Limitations

Only three vehicles, each with its own single driver; labels aligned by row order; speed may act as a shortcut; offline filtering. TS2Vec, sensor-position and augmentation ablation studies were not run.
