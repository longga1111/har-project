# Results of the reported run

Copied from the outputs of `notebooks/HAR_EfficientNetB0_vs_NaiveBayes.ipynb`
(Kaggle, 2× GPU, TensorFlow 2.21, MediaPipe 1.1.1, seed 42).

## Summary

| Model | Type | Accuracy | Precision | Recall | F1 | Training time | Validation images |
|---|---|---|---|---|---|---|---|
| EfficientNetB0 | Deep learning (CNN) | **78.13%** | 78.63% | 78.13% | **78.12%** | 15.9 min | 2,520 |
| Gaussian Naive Bayes | Statistical (PGM) | 27.48% | 27.28% | 27.48% | 24.70% | 3 s | 2,256 |

Precision, recall and F1 are weighted averages. Chance level for 15 balanced classes is 6.7%.

Naive Bayes is evaluated only on images where MediaPipe detected a person
(11,280 of 12,600, 89.5%), so its validation set differs from the CNN's.

## EfficientNetB0: per-class report

```
                    precision    recall  f1-score   support

           calling      0.748     0.726     0.737       168
          clapping      0.873     0.696     0.775       168
           cycling      0.965     0.988     0.976       168
           dancing      0.800     0.786     0.793       168
          drinking      0.723     0.839     0.777       168
            eating      0.865     0.881     0.873       168
          fighting      0.854     0.732     0.788       168
           hugging      0.759     0.768     0.763       168
          laughing      0.749     0.798     0.772       168
listening_to_music      0.603     0.768     0.675       168
           running      0.870     0.839     0.855       168
           sitting      0.654     0.619     0.636       168
          sleeping      0.830     0.845     0.838       168
           texting      0.746     0.613     0.673       168
      using_laptop      0.754     0.821     0.786       168

          accuracy                          0.781      2520
         macro avg      0.786     0.781     0.781      2520
      weighted avg      0.786     0.781     0.781      2520
```

## Naive Bayes: per-class report

```
                    precision    recall  f1-score   support

           calling      0.161     0.329     0.216       164
          clapping      0.200     0.023     0.041       130
           cycling      0.283     0.622     0.389       143
           dancing      0.551     0.320     0.405       153
          drinking      0.237     0.089     0.129       158
            eating      0.236     0.245     0.241       143
          fighting      0.185     0.192     0.188       125
           hugging      0.345     0.203     0.255       148
          laughing      0.391     0.622     0.480       164
listening_to_music      0.137     0.043     0.065       164
           running      0.359     0.500     0.418       150
           sitting      0.182     0.312     0.230       157
          sleeping      0.425     0.422     0.423       154
           texting      0.214     0.021     0.037       146
      using_laptop      0.174     0.134     0.151       157

          accuracy                          0.275      2256
         macro avg      0.272     0.272     0.245      2256
      weighted avg      0.273     0.275     0.247      2256
```
