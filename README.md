# Next-Day Wildfire Spread Prediction

Predicting where a wildfire will be burning **tomorrow**, from where it's burning today, what the weather is doing, and what the land looks like.

This repo goes with the research paper [*Next-Day Wildfire Spread Prediction with Environmental Data and Machine Learning*](https://www.researchgate.net/publication/397608909_Next-Day_Wildfire_Spread_Prediction_with_Environmental_Data_and_Machine_Learning). There's a copy in [`docs/Research_Paper.pdf`](docs/Research_Paper.pdf).

![Model prediction on a held-out test fire](docs/prediction_example.png)
<sub>A fire from the held-out test set: today's fire mask, the model's fire score, the predicted mask for tomorrow, and what actually burned.</sub>

---

## Why this matters

Once a wildfire takes hold, it's very hard to stop. What helps is knowing early which way it's heading, so crews can be sent ahead of it and nearby villages get more warning.

That matters most in rural areas. Farming communities and settlements on the edge of a forest are often the closest to a fire and the furthest from firefighting resources. They also tend to have the fewest monitoring tools. A next-day spread map from openly available satellite and weather data is cheap to produce, and it can help with:

- **Evacuation planning:** which villages and roads are likely to be inside the fire perimeter in 24 hours.
- **Resource allocation:** where to put limited crews, water and equipment before the fire gets there.
- **Geospatial monitoring:** a daily risk layer that can sit on top of existing GIS and remote-sensing workflows.

We kept the model simple on purpose: a linear regression whose behaviour you can explain to someone who doesn't work in ML. It's a transparent baseline to measure fancier models against.

## Internship context & acknowledgments

I built this project during my internship at the **Institute of Rural Development** and **One Space Dev**. The goal was to find out how well we can predict where a wildfire will spread the next day, so communities in its path get an earlier warning.

Thanks to both teams. The Institute of Rural Development kept the work focused on what it means for rural communities exposed to wildfires, and One Space Dev brought the geospatial and satellite-data side.

Thanks also to the authors of the Next Day Wildfire Spread dataset for making their data public.

## Dataset

We use the **[Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)** dataset on Kaggle (Huot et al.). It covers wildfires across the United States from **2012 to 2020**.

- Each sample is a **64 × 64 km tile at 1 km resolution**, centred on an active fire.
- The data comes as **TFRecord** files, already split into train (about 15k tiles), eval and test sets.
- Fire pixels are rare: only about **1.2% of pixels** are on fire the next day.
- Every tile has 12 input layers plus the target:

| Key in the data | What it is |
|---|---|
| `elevation` | Elevation (m) |
| `th` | Wind direction (degrees) |
| `vs` | Wind speed (m/s) |
| `tmmn` / `tmmx` | Minimum / maximum temperature (K) |
| `sph` | Specific humidity |
| `pr` | Precipitation (mm) |
| `pdsi` | Palmer Drought Severity Index |
| `NDVI` | Vegetation index |
| `population` | Population density |
| `erc` | Energy Release Component (fire danger index) |
| `PrevFireMask` | Fire mask on day *t* |
| **`FireMask`** | **Fire mask on day *t + 1* (target)** |

Fire masks use `1` = fire, `0` = no fire and `-1` = no data (cloud cover, sensor gaps).

![Sample tiles](docs/sample_tiles.png)
<sub>Five test tiles: the 11 environmental layers, today's fire mask, and tomorrow's fire mask (orange = fire, grey = no fire, black = no data).</sub>

## Methodology

```
TFRecords ──► clean ──► 12 layers + avg neighbour fire mask ──► StandardScaler ──► PCA ──► LinearRegression ──► fire score ──► threshold ──► fire / no fire
```

### 1. Loading and cleaning

[`dataset_reader.py`](dataset_reader.py) parses the TFRecords into full 64 × 64 tiles. Two kinds of data are thrown out:

- **Tiles whose previous-day fire mask has any `-1` pixels.** Guessing what was under a cloud yesterday would add noise to the most important input.
- **Pixels whose next-day label is `-1`.** There's nothing to learn from or score against.

### 2. The key feature: average neighbour fire mask

This is the main idea of the project.

Fire spreads to nearby ground, so whether a pixel burns tomorrow depends a lot on whether the pixels around it are burning today. The raw fire mask only says whether *this* pixel is on fire. It says nothing about what surrounds it.

So for every pixel we compute the **average fire value of its 8 surrounding neighbours**:

```
  1 │ 1 │ 1
 ───┼───┼───
  0 │ ? │ 1        ? = (1+1+1+0+1+0+0+1) / 8 = 0.625
 ───┼───┼───
  0 │ 0 │ 1
```

- `0` means nothing around it is burning.
- `1` means it's completely surrounded by fire.
- Values in between show how much fire is nearby. A pixel sitting next to a big fire front gets a high score even if it isn't burning yet, and that's exactly the pixel most likely to catch.

Edge and corner pixels average over the neighbours they actually have (5 or 3). The pixel itself is left out, so this feature adds information the raw mask doesn't have. It's implemented as a 3 × 3 convolution in `avg_neighbors` in [`process_arrays.py`](process_arrays.py), and `python process_arrays.py` checks it against the example above.

### 3. Features: all 12 variables + the neighbour feature

Every pixel of every tile becomes one row with **13 features**: the 12 input layers plus the average neighbour fire mask. Training uses about 4,000 tiles, which works out to roughly 16 million pixel rows.

### 4. PCA

The 13 features are on very different scales (metres, Kelvin, degrees, people per km²) and several of them move together; temperature and humidity, for example. So they're standardised first, and **PCA** then turns them into uncorrelated components. It keeps enough components to explain **95% of the variance**. On our training run that was **10 of 13 components (96.7%)**:

| Component | Variance | Mostly made of |
|---|---|---|
| PC0 | 20.6% | humidity, energy release component, elevation |
| PC1 | 16.5% | max / min temperature, energy release component |
| PC2 | 13.7% | **previous-day fire mask, average neighbour fire mask** |
| PC3 | 8.3% | wind speed, precipitation, population |
| PC4 | 7.9% | population, precipitation, wind direction |
| PC5–PC9 | 29.7% | wind direction, precipitation, drought, vegetation, … |

The fire-related information ends up almost entirely in PC2, which carries most of the predictive signal.

### 5. Model and threshold

The components go into a **scikit-learn `LinearRegression`** (squared-error loss), wrapped together with the scaler and PCA in a single `Pipeline`. The output is a continuous **fire score** for each pixel.

Because only about 1% of pixels burn, the scores rarely get near 1, and a 0.5 cut-off would predict "no fire" almost everywhere. So the decision threshold is tuned on the **eval split** to maximise F1 for the fire class (it came out at **0.04**). It's saved alongside the model.

### 6. Validation

- **10-fold cross-validation** (shuffled `KFold`) on the training pixels, scored by R².
- Final scores on the **eval** and the untouched **test** split.

## Results

Scores on the held-out **test split** (1,209 tiles, about 4.9 million pixels):

| Metric | Score |
|---|---|
| Accuracy | **97.8%** |
| F1 (weighted over fire / no-fire) | **0.98** |
| F1 (fire pixels only) | **0.37** |
| Precision / recall (fire pixels) | 0.29 / 0.52 |
| R² | 0.15 |
| 10-fold CV R² (train) | 0.13 ± 0.002 |

How to read these:

- **Accuracy and weighted F1 look great mostly because almost everything is "no fire."** A model that never predicted fire would still get about 98.8% accuracy.
- **The number that really matters is fire-class F1 (0.37).** The model finds about half of tomorrow's burning pixels (recall 0.52), and roughly 1 in 3.5 of the pixels it flags actually burns. That's in line with published baselines on this dataset: Huot et al. report fire-class F1 of roughly 0.3–0.4 for logistic regression, random forest and CNN models.
- **The neighbour feature carries most of the signal.** A model using only today's fire mask and the neighbour feature scores almost the same as the full 13-feature model. The environmental layers add little to a *linear* model, because their effect depends on things like wind direction relative to the fire front, and a straight-line fit can't capture that.

Note: the paper reports an R² of 0.89. That came from an earlier version of this code, which trained on a single batch of 100 small 32 × 32 crops and scored on the same kind of data. The numbers above come from the current pipeline: full tiles, thousands of training tiles, and an untouched test split. They're the ones to compare against.

## Project structure

```
├── dataset_reader.py      # TFRecord parsing, feature list, normalisation stats
├── process_input.py       # random / centre cropping of input + label tiles
├── process_arrays.py      # avg_neighbors() + per-pixel feature builder
├── train_models.py        # load data, train scaler+PCA+LinearRegression, evaluate, save
├── predict_wildfire.py    # load the saved model and predict tomorrow's fire mask
├── train_models.ipynb     # the original exploratory notebook
├── models/
│   └── wildfire_model.pkl # trained pipeline + decision threshold
├── docs/
│   ├── Research_Paper.pdf
│   ├── prediction_example.png
│   └── sample_tiles.png
└── requirements.txt
```

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/saurabbastola/Nextday-Wildfire-Prediction.git
cd Nextday-Wildfire-Prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.11 and TensorFlow 2.22.

### 2. Get the data (about 2 GB)

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) and put the `.tfrecord` files in a `wildfire_data/` folder at the repo root. With the Kaggle CLI:

```bash
kaggle datasets download -d fantineh/next-day-wildfire-spread -p wildfire_data --unzip
```

You should end up with files like `wildfire_data/next_day_wildfire_spread_train_00.tfrecord`. The `wildfire_data/` folder is git-ignored.

### 3. Train

```bash
python train_models.py
```

This takes a few minutes and a fair amount of RAM (lower `TRAIN_TILES` if you run out). It prints what PCA found, the cross-validation scores, and the eval and test metrics, then saves `models/wildfire_model.pkl` and `docs/sample_tiles.png`. To use more (or less) training data, change `TRAIN_TILES` at the top of the script.

### 4. Predict

```bash
python predict_wildfire.py
```

This picks an active fire from the test set, predicts the next day, and plots the prediction next to what actually happened. To use it on your own data:

```python
from predict_wildfire import predict_wildfire

score, fire_tomorrow = predict_wildfire(tile)  # tile: (H, W, 12) array, layers in INPUT_FEATURES order
```

## Future improvements

- **Non-linear models.** Gradient-boosted trees, and especially CNNs (U-Net style) or ConvLSTMs, can learn how wind direction and terrain push a fire front one way rather than another. That's where most of the remaining accuracy is.
- **Handle class imbalance directly.** Logistic regression with class weights, or focal loss for a neural network, instead of a regression score plus a tuned threshold.
- **Use all training data.** Currently about 4k of the 15k training tiles are used because of memory limits. Streaming the data, or sampling non-fire pixels, would let the model see everything.
- **Add real-time inputs.** Feed in live satellite fire detections (MODIS / VIIRS) and weather forecasts to get an operational daily map, and test it on regions outside the US, including Nepal.

## Citation

If this work is useful to you, please cite the [paper on ResearchGate](https://www.researchgate.net/publication/397608909_Next-Day_Wildfire_Spread_Prediction_with_Environmental_Data_and_Machine_Learning) and the dataset:

> F. Huot, R. L. Hu, N. Goyal, T. Sankar, M. Ihme, Y.-F. Chen, "Next Day Wildfire Spread: A Machine Learning Dataset to Predict Wildfire Spreading From Remote-Sensing Data," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 60, 2022.
