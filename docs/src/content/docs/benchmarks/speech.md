---
title: Speech results
---

Two speech recognizers, before fine-tuning: Wav2Vec2 Base, an encoder that reads letters off the audio, and Whisper Small, an encoder and a decoder that writes the text. [How to read the numbers](importance-methods.md#how-to-read-the-numbers)

## What stands out

- **Both have much to spare, if the right groups go.** With trial removal, Wav2Vec2 Base loses 30% of its parameters, and its error rate rises from 3.5% to 4.7%. Whisper Small loses 21%, and its error rate rises from 3.4% to 9.6%. All but two of its 15 removals are in the decoder.
- **Every other score breaks Whisper Small** before 20% of its parameters are gone. Activation Taylor per parameter comes closest: it frees 11% for an error rate of 12.3%.
- **It pays to divide activation Taylor by the parameters,** on both models.
- **Last layer first and activation Taylor make the same first five removals** on Wav2Vec2 Base. Four of them free 15% of the parameters for an error rate of 5.1%, and the fifth breaks the model.
- **Weight scores do not help.** They break Wav2Vec2 Base with their first or second removal, as every random order does. On Whisper Small, random orders keep more at the same size.

## Quality at each size

![Two panels, one for each speech recognizer: the word accuracy that each importance score keeps while up to 20% of the parameters are removed.](../../../../public/benchmarks/figures/speech.svg)

**Word error rate in %, lower is better**, averaged over the sizes down to 20% fewer parameters. A rate above 100% counts as 100%:

<!-- speech: average over the sizes -->

| Score | Wav2Vec2 Base | Whisper Small |
| --- | ---: | ---: |
| *Untouched model* | *3.5* | *3.4* |
| Trial removal, per parameter | **4.9** | **5.5** |
| Activation Taylor | 26.9 | 68.9 |
| Activation Taylor, per parameter | 14.8 | 36.4 |
| Weight Taylor | 76.3 | 82.4 |
| Weight magnitude | 99.2 | 86.8 |
| Last layer first | 26.9 | 76.0 |
| Random | 100.0 | 79.4 |

<!-- end -->

## Models and data

<!-- speech: models -->

| Model | Parameters | Groups | Untouched word error rate | Parameters removed at 90% quality |
| --- | ---: | ---: | ---: | ---: |
| Wav2Vec2 Base | 94.4 M | 24 | 3.5 | at least 30% |
| Whisper Small | 241.7 M | 60 | 3.4 | at least 20% |

<!-- end -->

**Data:** LibriSpeech, 64 utterances of 6 to 10 seconds from dev-clean for the scores and 200 from test-clean for the results.

## Run it

```bash
bash examples/speech_models/run_importance.sh
```

[The guide](../../../../../examples/speech_models/README.md#benchmark-results) says what it downloads. [All settings](run.md#a-part-of-it)

## More numbers

<details>
<summary>Average over the first 8 removals</summary>

A removal counts the same however many parameters it frees, which helps scores that remove small groups.

<!-- speech: average over the removals -->

| Score | Wav2Vec2 Base | Whisper Small |
| --- | ---: | ---: |
| *Untouched model* | *3.5* | *3.4* |
| Trial removal, per parameter | **4.9** | **4.2** |
| Activation Taylor | 49.9 | 20.0 |
| Activation Taylor, per parameter | 40.4 | 13.8 |
| Weight Taylor | 87.7 | 54.6 |
| Weight magnitude | 99.2 | 68.1 |
| Last layer first | 36.2 | 57.3 |
| Random | 100.0 | 59.7 |

<!-- end -->

![Two panels, one for each speech recognizer: the word accuracy that each importance score keeps over the first eight removals.](../../../../public/benchmarks/figures/speech-removals.svg)

</details>

<details>
<summary>Every removal</summary>

Word error rate in %, with the share of the parameters that is gone.

<!-- speech: every removal -->

**Wav2Vec2 Base**, untouched 3.5

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 4.3 <sub>−5.0%</sub> | 3.6 <sub>−7.5%</sub> | 5.4 <sub>−13%</sub> | 3.8 <sub>−15%</sub> | 6.1 <sub>−20%</sub> | 4.2 <sub>−23%</sub> | 6.7 <sub>−28%</sub> | 4.7 <sub>−30%</sub> |
| Activation Taylor | 7.4 <sub>−5.0%</sub> | 3.9 <sub>−7.5%</sub> | 13.9 <sub>−13%</sub> | 5.1 <sub>−15%</sub> | 81.9 <sub>−20%</sub> | 87.1 <sub>−25%</sub> | 99.9 <sub>−30%</sub> |  |
| Activation Taylor, per parameter | 7.4 <sub>−5.0%</sub> | 3.9 <sub>−7.5%</sub> | 13.9 <sub>−13%</sub> | 19.9 <sub>−18%</sub> | 31.6 <sub>−23%</sub> | 46.6 <sub>−28%</sub> | 99.8 <sub>−33%</sub> |  |
| Weight Taylor | 7.4 <sub>−5.0%</sub> | 99.2 <sub>−7.5%</sub> |  |  |  |  |  |  |
| Weight magnitude | 99.2 <sub>−2.5%</sub> |  |  |  |  |  |  |  |
| Last layer first | 7.4 <sub>−5.0%</sub> | 3.9 <sub>−7.5%</sub> | 13.9 <sub>−13%</sub> | 5.1 <sub>−15%</sub> | 81.9 <sub>−20%</sub> | 21.4 <sub>−23%</sub> | 89.7 <sub>−28%</sub> | 66.7 <sub>−30%</sub> |
| Random 1 | 99.9 <sub>−2.5%</sub> |  |  |  |  |  |  |  |
| Random 2 | 100.0 <sub>−2.5%</sub> |  |  |  |  |  |  |  |
| Random 3 | 100.0 <sub>−2.5%</sub> |  |  |  |  |  |  |  |

**Whisper Small**, untouched 3.4

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 3.7 <sub>−1.0%</sub> | 4.0 <sub>−2.0%</sub> | 4.0 <sub>−3.9%</sub> | 3.6 <sub>−4.9%</sub> | 4.0 <sub>−6.8%</sub> | 4.3 <sub>−7.8%</sub> | 4.8 <sub>−9.8%</sub> | 5.2 <sub>−12%</sub> | 5.4 <sub>−13%</sub> | 5.9 <sub>−14%</sub> | 5.6 <sub>−15%</sub> | 6.2 <sub>−17%</sub> | 6.6 <sub>−18%</sub> | 10.4 <sub>−19%</sub> | 9.6 <sub>−21%</sub> |
| Activation Taylor | 3.5 <sub>−1.0%</sub> | 4.2 <sub>−2.0%</sub> | 5.0 <sub>−2.9%</sub> | 7.4 <sub>−3.9%</sub> | 14.2 <sub>−4.9%</sub> | 22.2 <sub>−5.9%</sub> | 20.6 <sub>−6.8%</sub> | 83.1 <sub>−7.8%</sub> | 100.0 <sub>−8.8%</sub> |  |  |  |  |  |  |
| Activation Taylor, per parameter | 3.5 <sub>−2.0%</sub> | 3.7 <sub>−2.9%</sub> | 4.1 <sub>−4.9%</sub> | 4.8 <sub>−6.8%</sub> | 9.5 <sub>−8.8%</sub> | 12.3 <sub>−11%</sub> | 30.3 <sub>−13%</sub> | 42.1 <sub>−15%</sub> | 89.4 <sub>−17%</sub> | 97.0 <sub>−18%</sub> | 100.0 <sub>−19%</sub> |  |  |  |  |
| Weight Taylor | 4.0 <sub>−1.0%</sub> | 4.5 <sub>−2.0%</sub> | 13.7 <sub>−2.9%</sub> | 30.3 <sub>−3.9%</sub> | 84.0 <sub>−4.9%</sub> | 100.0 <sub>−5.9%</sub> |  |  |  |  |  |  |  |  |  |
| Weight magnitude | 4.0 <sub>−1.0%</sub> | 4.5 <sub>−2.0%</sub> | 43.9 <sub>−2.9%</sub> | 98.5 <sub>−3.9%</sub> |  |  |  |  |  |  |  |  |  |  |  |
| Last layer first | 10.4 <sub>−2.0%</sub> | 14.1 <sub>−2.9%</sub> | 17.6 <sub>−3.9%</sub> | 39.7 <sub>−5.9%</sub> | 90.3 <sub>−6.8%</sub> | 90.5 <sub>−7.8%</sub> | 96.2 <sub>−9.8%</sub> | 100.0 <sub>−11%</sub> |  |  |  |  |  |  |  |
| Random 1 | 3.5 <sub>−1.0%</sub> | 3.7 <sub>−2.9%</sub> | 8.7 <sub>−3.9%</sub> | 90.2 <sub>−5.9%</sub> | 96.2 <sub>−6.8%</sub> | 94.4 <sub>−7.8%</sub> | 99.9 <sub>−9.8%</sub> |  |  |  |  |  |  |  |  |
| Random 2 | 3.7 <sub>−1.0%</sub> | 3.8 <sub>−2.0%</sub> | 100.0 <sub>−3.9%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |
| Random 3 | 4.5 <sub>−1.0%</sub> | 4.8 <sub>−2.9%</sub> | 5.5 <sub>−3.9%</sub> | 7.1 <sub>−5.9%</sub> | 12.4 <sub>−6.8%</sub> | 98.4 <sub>−7.8%</sub> |  |  |  |  |  |  |  |  |  |

<!-- end -->

</details>
