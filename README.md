# Speech-Identifier

Text-independent **speaker identification** with MFCC features and per-speaker Gaussian Mixture Models, implemented in Python with scikit-learn.

## Approach

1. **Feature extraction.** Each recording is converted to 13-dimensional MFCCs (`python_speech_features`, `nfft=1103`), giving one feature vector per analysis window.
2. **Speaker models.** One `GaussianMixture(n_components=2)` is fit per speaker on that speaker's MFCC frames, so each model approximates the speaker's spectral distribution.
3. **Decision rule.** For a test clip, every frame is scored under all speaker models (log-likelihood) and assigned to the best-scoring speaker. The clip label is the majority vote over its frames, which makes the decision robust to individual noisy frames.

## Results

On 30 labelled test clips across 6 speakers, the system identifies the correct speaker for **29 of 30 (96.7%)**. It also maps all 6 unlabelled clips to the expected speakers.

## Repository layout

```
Speaker_data/
├── Voice_Samples_Training/   # training recordings, one folder per speaker
└── Testing_Audio/            # labelled and unlabelled test clips
Q2.2-Speech recognition.ipynb # full pipeline
```

## Usage

```bash
pip install numpy pandas scipy scikit-learn python_speech_features
jupyter notebook "Q2.2-Speech recognition.ipynb"
```

Set the data paths at the top of the notebook to `Speaker_data/`.

## Future work

Choose the number of mixture components with BIC, add delta/delta-delta MFCCs, evaluate on a larger speaker set with a held-out recording split, and compare against a UBM-GMM baseline.
