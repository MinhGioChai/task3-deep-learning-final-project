# Task 3 – Deep Learning Final Project: Reading Words in Photos (Image-to-Sequence)

Read the word in a photo (shop signs, posters, road signs) and output its characters, using a **CNN Encoder + LSTM Decoder**, without and with **Attention**, on the **IIIT-5K Words** dataset.

The full explanation of the data, the code and the results is in [`Task3_Explanation.docx`](Task3_Explanation.docx).

## Files

| File | What it is |
|---|---|
| `prepare_data.py` | Converts the dataset images to 32 × 128 grayscale with upper-case labels and saves `data/iiit5k_32x128.npz` |
| `Task3_Image_to_Sequence.ipynb` | Main notebook: text → numbers, metrics, Model 1 (no attention), Model 2 (attention), 3 runs each, results, example predictions, training curves |
| `Task3_Explanation.docx` | Explanation of everything we did |
| `data/*.parquet` | Original dataset files from Hugging Face |
| `data/iiit5k_32x128.npz` | Prepared images and labels |

## How to run

1. Install Python 3 with `tensorflow`, `scikit-learn`, `pandas`, `pyarrow`, `pillow` and `matplotlib`.
2. `python prepare_data.py` (creates `data/iiit5k_32x128.npz`; already included).
3. Open `Task3_Image_to_Sequence.ipynb` and run all cells (about 30–50 minutes on a CPU).

## Results (test set, 3,000 images, average ± std of 3 runs)

| Model | Word accuracy | CER (character error rate) |
|---|---|---|
| Model 1 – CNN + LSTM decoder | 12.4% ± 0.8% | 0.677 ± 0.017 |
| Model 2 – CNN + LSTM decoder + Attention | **32.4% ± 3.3%** | **0.384 ± 0.031** |

## Dataset

IIIT-5K Words (Mishra, Alahari & Jawahar, BMVC 2012), Hugging Face version [`MiXaiLL76/IIIT5K_OCR`](https://huggingface.co/datasets/MiXaiLL76/IIIT5K_OCR) (MIT license): 2,000 training and 3,000 test word images. To download it again:

```
hf download MiXaiLL76/IIIT5K_OCR --repo-type dataset --local-dir .
```
