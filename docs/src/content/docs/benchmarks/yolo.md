---
title: YOLO results
---

Six Ultralytics detectors, before fine-tuning: the smallest model of four generations, and the large model of the last two. [How to read the numbers](importance-methods.md#how-to-read-the-numbers)

## What stands out

- **Trial removal per parameter keeps the most mAP on four of six.** On YOLOv8n, activation Taylor per parameter is 2 points ahead. On YOLO26l, plain activation Taylor is level with it.
- **The large detectors have more to spare.** With 5.7% fewer parameters, YOLO11l keeps 93% of its mAP and YOLO26l 88%. The small ones lose a tenth before 5% of the parameters are gone.
- **The curves of the small detectors drop once, then stay level.** The drop is the first group of the block that feeds the detection of large objects. It costs 37 to 50% of the mAP, and the rest of the block almost nothing.
- **Weight Taylor suits only the large detectors, and only at first.** After seven removals, YOLO11l kept 98% of its mAP with 1.4% fewer parameters, and YOLO26l 93% with 1.3% fewer. Weight magnitude breaks every detector.

## Quality at each size

![Six panels, one for each detector: the mAP that each importance score keeps while up to 10% of the parameters are removed, 5% for the two large detectors.](../../../../public/benchmarks/figures/yolo.svg)

**mAP50–95 in %**, averaged over the sizes down to 10% fewer parameters, 5% for YOLO11l and YOLO26l:

<!-- yolo: average over the sizes -->

| Score | YOLOv5nu | YOLOv8n | YOLO11n | YOLO26n | YOLO11l | YOLO26l |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Untouched model* | *35.6* | *39.0* | *40.4* | *41.3* | *54.8* | *54.9* |
| Trial removal, per parameter | **21.3** | 23.0 | **30.3** | **32.0** | **52.4** | 51.8 |
| Trial removal, per MAC | 17.9 | 17.6 | 25.3 | 27.2 | **52.4** | 51.1 |
| Activation Taylor | 18.9 | 21.5 | 22.9 | 20.8 | 49.1 | **51.9** |
| Activation Taylor, per parameter | 19.0 | **24.8** | 21.9 | 21.3 | 48.4 | 44.6 |
| Weight Taylor | 0.5 | 1.5 | 6.1 | 4.9 | 44.6 | 24.9 |
| Weight magnitude | 5.2 | 2.5 | 1.5 | 1.6 | 0.2 | 0.6 |
| Last layer first | 18.6 | 21.1 | 21.1 | 20.7 | 41.2 | 34.9 |
| Random | 2.4 | 1.3 | 4.9 | 13.4 | 16.5 | 13.9 |

<!-- end -->

## Models and data

<!-- yolo: models -->

| Model | Parameters | MACs | Groups | Untouched mAP50–95 | Parameters removed at 90% quality | MACs removed at 90% quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv5nu | 2.7 M | 3.89 G | 43 | 35.6 | 0% | 0% |
| YOLOv8n | 3.2 M | 4.40 G | 40 | 39.0 | 0% | 0% |
| YOLO11n | 2.6 M | 3.27 G | 51 | 40.4 | 4% | 1% |
| YOLO26n | 2.6 M | 3.02 G | 60 | 41.3 | 3% | 1% |
| YOLO11l | 25.4 M | 43.63 G | 113 | 54.8 | at least 5% | at least 4% |
| YOLO26l | 26.3 M | 46.70 G | 105 | 54.9 | 5% | 3% |

<!-- end -->

**Data:** COCO val2017, 128 images for the scores and 500 others for the results.

## Run it

```bash
bash examples/Yolov/run_importance.sh
```

[The guide](../../../../../examples/Yolov/README.md#benchmark-results) says what it downloads. [All settings](run.md#a-part-of-it)

## Two kernels of activation Taylor

Within one image, a channel has a term for every position. By default activation Taylor adds their absolute values. With `multivariable=True` it adds the terms and then takes the absolute value. Neither is ahead on every detector:

| Detector | Untouched | Sizes compared | Default | `multivariable=True` |
|---|---:|---:|---:|---:|
| YOLOv5nu | 35.6 | 0–18.9% smaller | **20.1** | 8.0 |
| YOLOv8n | 39.0 | 0–14.1% smaller | **24.5** | 10.2 |
| YOLO11n | 40.4 | 0–11.2% smaller | 28.0 | **29.2** |
| YOLO26n | 41.3 | 0–5.9% smaller | 32.1 | **34.7** |

- **Values:** mAP50–95 in %, averaged over the sizes that both runs reach within 8 removals. Each size counts the last larger model, not the next smaller one as in the tables above, so these averages are higher.
- **The costliest removal** of each run takes 9 to 19 mAP. Under the default it is the first or the second.
- **Recorded** on the CPU with an earlier version of the example, with the same numbers of images.

## More numbers

<details>
<summary>Average over the first 8 removals</summary>

A removal counts the same however many parameters it frees, which helps scores that remove small groups.

<!-- yolo: average over the removals -->

| Score | YOLOv5nu | YOLOv8n | YOLO11n | YOLO26n | YOLO11l | YOLO26l |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Untouched model* | *35.6* | *39.0* | *40.4* | *41.3* | *54.8* | *54.9* |
| Trial removal, per parameter | **16.5** | **17.0** | 26.9 | 31.0 | 52.8 | 52.0 |
| Trial removal, per MAC | 14.5 | 15.4 | **30.3** | **33.7** | 52.8 | 50.9 |
| Activation Taylor | 12.6 | 14.1 | 23.8 | 22.7 | 49.5 | 51.4 |
| Activation Taylor, per parameter | 11.4 | 11.8 | 21.5 | 16.1 | 46.4 | 41.4 |
| Weight Taylor | 2.3 | 1.3 | 15.2 | 27.7 | **54.4** | **52.6** |
| Weight magnitude | 10.1 | 8.7 | 5.7 | 10.3 | 1.1 | 15.8 |
| Last layer first | 14.1 | 14.7 | 20.1 | 14.7 | 41.2 | 28.3 |
| Random | 1.0 | 0.7 | 3.9 | 6.3 | 11.2 | 12.1 |

<!-- end -->

![Six panels, one for each detector: the mAP that each importance score keeps over the first eight removals.](../../../../public/benchmarks/figures/yolo-removals.svg)

</details>

<details>
<summary>Every removal</summary>

mAP50–95 in %, with the share of the parameters that is gone.

<!-- yolo: every removal -->

**YOLOv5nu**, untouched 35.6

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 31.3 <sub>−2.5%</sub> | 17.9 <sub>−8.0%</sub> | 18.5 <sub>−8.7%</sub> | 18.1 <sub>−11%</sub> | 17.7 <sub>−19%</sub> | 14.4 <sub>−24%</sub> | 10.1 <sub>−25%</sub> | 3.7 <sub>−27%</sub> |
| Trial removal, per MAC | 31.3 <sub>−2.5%</sub> | 19.6 <sub>−4.0%</sub> | 11.9 <sub>−9.6%</sub> | 12.3 <sub>−10%</sub> | 12.2 <sub>−13%</sub> | 12.0 <sub>−20%</sub> | 10.1 <sub>−25%</sub> | 6.6 <sub>−27%</sub> |
| Activation Taylor | 19.1 <sub>−2.5%</sub> | 18.8 <sub>−8.0%</sub> | 18.8 <sub>−8.7%</sub> | 18.6 <sub>−16%</sub> | 9.9 <sub>−17%</sub> | 9.2 <sub>−19%</sub> | 3.4 <sub>−23%</sub> | 3.4 <sub>−29%</sub> |
| Activation Taylor, per parameter | 19.2 <sub>−5.6%</sub> | 18.8 <sub>−8.0%</sub> | 18.6 <sub>−16%</sub> | 15.1 <sub>−21%</sub> | 4.6 <sub>−25%</sub> | 4.8 <sub>−31%</sub> | 4.9 <sub>−34%</sub> | 5.0 <sub>−40%</sub> |
| Weight Taylor | 16.2 <sub>−0.2%</sub> | 0.3 <sub>−0.2%</sub> |  |  |  |  |  |  |
| Weight magnitude | 26.0 <sub>−0.2%</sub> | 13.6 <sub>−0.3%</sub> | 14.8 <sub>−0.6%</sub> | 11.8 <sub>−1.2%</sub> | 13.5 <sub>−3.6%</sub> | 0.4 <sub>−3.7%</sub> |  |  |
| Last layer first | 18.6 <sub>−2.5%</sub> | 18.6 <sub>−10%</sub> | 18.6 <sub>−16%</sub> | 18.6 <sub>−16%</sub> | 14.3 <sub>−21%</sub> | 7.8 <sub>−22%</sub> | 8.0 <sub>−27%</sub> | 8.0 <sub>−28%</sub> |
| Random 1 | 9.1 <sub>−1.4%</sub> | 4.6 <sub>−7.0%</sub> | 0.0 <sub>−9.9%</sub> |  |  |  |  |  |
| Random 2 | 0.0 <sub>−0.2%</sub> |  |  |  |  |  |  |  |
| Random 3 | 4.2 <sub>−7.4%</sub> | 1.5 <sub>−7.7%</sub> | 0.6 <sub>−9.2%</sub> |  |  |  |  |  |

**YOLOv8n**, untouched 39.0

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 34.9 <sub>−2.1%</sub> | 19.9 <sub>−9.4%</sub> | 20.0 <sub>−14%</sub> | 20.0 <sub>−18%</sub> | 20.1 <sub>−24%</sub> | 11.6 <sub>−32%</sub> | 4.8 <sub>−43%</sub> | 4.4 <sub>−49%</sub> |
| Trial removal, per MAC | 34.9 <sub>−0.3%</sub> | 23.0 <sub>−2.9%</sub> | 14.8 <sub>−7.5%</sub> | 15.7 <sub>−13%</sub> | 13.8 <sub>−16%</sub> | 12.3 <sub>−22%</sub> | 5.7 <sub>−30%</sub> | 3.2 <sub>−41%</sub> |
| Activation Taylor | 22.3 <sub>−2.6%</sub> | 21.2 <sub>−7.3%</sub> | 21.2 <sub>−13%</sub> | 10.8 <sub>−14%</sub> | 10.6 <sub>−15%</sub> | 10.6 <sub>−16%</sub> | 7.6 <sub>−17%</sub> | 8.5 <sub>−19%</sub> |
| Activation Taylor, per parameter | 24.7 <sub>−4.7%</sub> | 24.8 <sub>−10%</sub> | 12.5 <sub>−21%</sub> | 12.0 <sub>−23%</sub> | 11.8 <sub>−30%</sub> | 7.6 <sub>−38%</sub> | 0.6 <sub>−49%</sub> |  |
| Weight Taylor | 3.4 <sub>−0.0%</sub> | 2.9 <sub>−0.7%</sub> | 1.6 <sub>−3.3%</sub> | 1.3 <sub>−5.4%</sub> | 1.3 <sub>−10%</sub> | 0.1 <sub>−10%</sub> |  |  |
| Weight magnitude | 34.9 <sub>−0.3%</sub> | 16.9 <sub>−0.6%</sub> | 14.8 <sub>−0.9%</sub> | 1.8 <sub>−2.9%</sub> | 0.4 <sub>−3.0%</sub> |  |  |  |
| Last layer first | 21.1 <sub>−7.3%</sub> | 21.1 <sub>−11%</sub> | 21.0 <sub>−17%</sub> | 21.1 <sub>−22%</sub> | 12.1 <sub>−30%</sub> | 6.7 <sub>−32%</sub> | 7.1 <sub>−33%</sub> | 7.2 <sub>−36%</sub> |
| Random 1 | 4.2 <sub>−7.0%</sub> | 3.5 <sub>−7.2%</sub> | 2.2 <sub>−16%</sub> | 3.0 <sub>−21%</sub> | 1.5 <sub>−22%</sub> | 0.5 <sub>−24%</sub> |  |  |
| Random 2 | 0.9 <sub>−2.6%</sub> | 0.0 <sub>−2.6%</sub> |  |  |  |  |  |  |
| Random 3 | 0.1 <sub>−3.6%</sub> |  |  |  |  |  |  |  |

**YOLO11n**, untouched 40.4

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 40.2 <sub>−0.6%</sub> | 38.0 <sub>−3.2%</sub> | 37.3 <sub>−3.8%</sub> | 32.7 <sub>−5.7%</sub> | 24.3 <sub>−8.6%</sub> | 18.4 <sub>−11%</sub> | 12.4 <sub>−14%</sub> | 12.3 <sub>−17%</sub> |  |  |
| Trial removal, per MAC | 40.2 <sub>−0.6%</sub> | 38.0 <sub>−3.2%</sub> | 34.1 <sub>−3.5%</sub> | 33.7 <sub>−4.2%</sub> | 33.2 <sub>−4.3%</sub> | 22.9 <sub>−5.6%</sub> | 22.4 <sub>−6.4%</sub> | 17.7 <sub>−6.8%</sub> | 15.0 <sub>−8.4%</sub> | 9.1 <sub>−10%</sub> |
| Activation Taylor | 40.2 <sub>−0.6%</sub> | 22.5 <sub>−3.8%</sub> | 21.5 <sub>−6.6%</sub> | 21.5 <sub>−9.4%</sub> | 21.5 <sub>−11%</sub> | 21.5 <sub>−13%</sub> | 21.2 <sub>−13%</sub> | 20.3 <sub>−14%</sub> |  |  |
| Activation Taylor, per parameter | 22.6 <sub>−3.1%</sub> | 22.5 <sub>−3.8%</sub> | 21.5 <sub>−6.6%</sub> | 21.5 <sub>−9.4%</sub> | 21.5 <sub>−11%</sub> | 21.5 <sub>−13%</sub> | 21.5 <sub>−18%</sub> | 19.6 <sub>−21%</sub> |  |  |
| Weight Taylor | 40.2 <sub>−0.6%</sub> | 39.5 <sub>−0.8%</sub> | 38.7 <sub>−1.4%</sub> | 0.7 <sub>−1.5%</sub> |  |  |  |  |  |  |
| Weight magnitude | 35.8 <sub>−0.4%</sub> | 6.1 <sub>−0.6%</sub> | 3.6 <sub>−0.8%</sub> | 0.0 <sub>−1.2%</sub> |  |  |  |  |  |  |
| Last layer first | 21.0 <sub>−5.4%</sub> | 21.2 <sub>−7.8%</sub> | 21.3 <sub>−9.1%</sub> | 21.3 <sub>−11%</sub> | 21.3 <sub>−13%</sub> | 21.3 <sub>−14%</sub> | 21.4 <sub>−17%</sub> | 12.0 <sub>−26%</sub> |  |  |
| Random 1 | 20.3 <sub>−2.0%</sub> | 10.0 <sub>−3.8%</sub> | 0.2 <sub>−3.8%</sub> |  |  |  |  |  |  |  |
| Random 2 | 19.0 <sub>−1.7%</sub> | 14.7 <sub>−3.7%</sub> | 3.0 <sub>−6.2%</sub> | 0.0 <sub>−6.7%</sub> |  |  |  |  |  |  |
| Random 3 | 21.8 <sub>−0.6%</sub> | 0.6 <sub>−6.3%</sub> |  |  |  |  |  |  |  |  |

**YOLO26n**, untouched 41.3

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 41.0 <sub>−0.2%</sub> | 38.0 <sub>−2.7%</sub> | 37.1 <sub>−3.4%</sub> | 34.7 <sub>−6.0%</sub> | 34.7 <sub>−6.1%</sub> | 29.3 <sub>−8.7%</sub> | 16.7 <sub>−16%</sub> | 16.7 <sub>−18%</sub> |  |  |  |  |  |
| Trial removal, per MAC | 41.0 <sub>−0.2%</sub> | 40.3 <sub>−0.2%</sub> | 37.4 <sub>−2.8%</sub> | 36.9 <sub>−3.4%</sub> | 30.7 <sub>−3.8%</sub> | 30.4 <sub>−4.0%</sub> | 27.3 <sub>−4.7%</sub> | 25.3 <sub>−7.3%</sub> | 17.4 <sub>−8.6%</sub> | 15.7 <sub>−9.4%</sub> | 13.3 <sub>−9.5%</sub> | 12.2 <sub>−9.8%</sub> | 8.7 <sub>−11%</sub> |
| Activation Taylor | 40.7 <sub>−0.2%</sub> | 21.7 <sub>−3.4%</sub> | 20.8 <sub>−3.4%</sub> | 20.4 <sub>−6.0%</sub> | 19.7 <sub>−8.0%</sub> | 19.5 <sub>−15%</sub> | 19.5 <sub>−19%</sub> | 19.4 <sub>−19%</sub> |  |  |  |  |  |
| Activation Taylor, per parameter | 21.9 <sub>−3.2%</sub> | 21.5 <sub>−5.8%</sub> | 20.7 <sub>−12%</sub> | 20.7 <sub>−15%</sub> | 20.7 <sub>−18%</sub> | 12.4 <sub>−25%</sub> | 7.2 <sub>−28%</sub> | 3.3 <sub>−35%</sub> |  |  |  |  |  |
| Weight Taylor | 40.7 <sub>−0.2%</sub> | 40.1 <sub>−0.2%</sub> | 39.5 <sub>−0.4%</sub> | 39.4 <sub>−1.0%</sub> | 37.1 <sub>−1.2%</sub> | 12.6 <sub>−1.2%</sub> | 5.9 <sub>−1.3%</sub> | 6.6 <sub>−1.7%</sub> | 0.1 <sub>−1.9%</sub> |  |  |  |  |
| Weight magnitude | 40.9 <sub>−0.0%</sub> | 33.8 <sub>−0.4%</sub> | 7.2 <sub>−0.7%</sub> | 0.0 <sub>−0.9%</sub> |  |  |  |  |  |  |  |  |  |
| Last layer first | 20.7 <sub>−8.6%</sub> | 20.7 <sub>−10%</sub> | 20.7 <sub>−12%</sub> | 20.7 <sub>−15%</sub> | 12.3 <sub>−25%</sub> | 12.3 <sub>−27%</sub> | 4.9 <sub>−28%</sub> | 5.1 <sub>−29%</sub> |  |  |  |  |  |
| Random 1 | 41.0 <sub>−0.6%</sub> | 20.1 <sub>−7.0%</sub> | 7.4 <sub>−7.8%</sub> | 0.1 <sub>−8.3%</sub> |  |  |  |  |  |  |  |  |  |
| Random 2 | 21.5 <sub>−1.8%</sub> | 0.0 <sub>−2.2%</sub> |  |  |  |  |  |  |  |  |  |  |  |
| Random 3 | 38.5 <sub>−2.6%</sub> | 14.2 <sub>−12%</sub> | 5.3 <sub>−14%</sub> | 0.3 <sub>−14%</sub> |  |  |  |  |  |  |  |  |  |

**YOLO11l**, untouched 54.8

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 54.6 <sub>−0.0%</sub> | 53.0 <sub>−1.2%</sub> | 53.0 <sub>−1.4%</sub> | 53.6 <sub>−1.7%</sub> | 52.6 <sub>−2.9%</sub> | 51.8 <sub>−4.0%</sub> | 51.6 <sub>−4.3%</sub> | 52.1 <sub>−4.5%</sub> | 51.0 <sub>−5.7%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |
| Trial removal, per MAC | 54.6 <sub>−0.0%</sub> | 53.0 <sub>−1.2%</sub> | 52.7 <sub>−2.3%</sub> | 52.6 <sub>−2.6%</sub> | 52.6 <sub>−2.9%</sub> | 52.4 <sub>−4.0%</sub> | 52.3 <sub>−4.3%</sub> | 52.1 <sub>−4.5%</sub> | 51.9 <sub>−4.6%</sub> | 50.1 <sub>−5.8%</sub> |  |  |  |  |  |  |  |  |  |  |  |
| Activation Taylor | 54.8 <sub>−0.3%</sub> | 54.7 <sub>−0.5%</sub> | 53.7 <sub>−1.7%</sub> | 53.6 <sub>−1.9%</sub> | 49.6 <sub>−3.1%</sub> | 44.6 <sub>−4.3%</sub> | 42.6 <sub>−5.4%</sub> | 42.7 <sub>−5.7%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Activation Taylor, per parameter | 54.8 <sub>−0.3%</sub> | 53.8 <sub>−1.4%</sub> | 50.2 <sub>−2.6%</sub> | 45.7 <sub>−3.8%</sub> | 43.2 <sub>−4.9%</sub> | 42.4 <sub>−6.1%</sub> | 40.6 <sub>−9.6%</sub> | 40.6 <sub>−9.7%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Weight Taylor | 54.8 <sub>−0.3%</sub> | 54.7 <sub>−0.5%</sub> | 54.8 <sub>−0.8%</sub> | 54.8 <sub>−1.0%</sub> | 55.0 <sub>−1.3%</sub> | 54.7 <sub>−1.4%</sub> | 53.9 <sub>−1.4%</sub> | 52.7 <sub>−1.8%</sub> | 51.9 <sub>−1.8%</sub> | 52.1 <sub>−2.1%</sub> | 47.7 <sub>−2.5%</sub> | 46.4 <sub>−2.5%</sub> | 46.1 <sub>−2.8%</sub> | 45.0 <sub>−3.1%</sub> | 42.8 <sub>−3.3%</sub> | 41.8 <sub>−3.8%</sub> | 37.8 <sub>−3.8%</sub> | 30.5 <sub>−4.2%</sub> | 28.4 <sub>−4.5%</sub> | 26.5 <sub>−4.9%</sub> | 23.2 <sub>−5.0%</sub> |
| Weight magnitude | 2.1 <sub>−0.1%</sub> | 4.0 <sub>−0.1%</sub> | 1.3 <sub>−0.4%</sub> | 1.2 <sub>−0.6%</sub> | 0.0 <sub>−0.6%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Last layer first | 41.2 <sub>−3.6%</sub> | 41.3 <sub>−5.0%</sub> | 41.2 <sub>−5.2%</sub> | 41.2 <sub>−5.8%</sub> | 41.2 <sub>−6.4%</sub> | 41.3 <sub>−6.6%</sub> | 41.3 <sub>−8.0%</sub> | 41.3 <sub>−8.2%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Random 1 | 54.7 <sub>−0.3%</sub> | 53.0 <sub>−0.5%</sub> | 16.2 <sub>−5.1%</sub> | 15.5 <sub>−6.6%</sub> | 0.0 <sub>−6.9%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Random 2 | 19.5 <sub>−3.4%</sub> | 18.4 <sub>−3.6%</sub> | 18.3 <sub>−4.8%</sub> | 0.0 <sub>−5.8%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Random 3 | 26.7 <sub>−0.1%</sub> | 24.6 <sub>−1.2%</sub> | 21.9 <sub>−2.4%</sub> | 0.1 <sub>−14%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

**YOLO26l**, untouched 54.9

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 54.4 <sub>−0.1%</sub> | 54.2 <sub>−0.3%</sub> | 52.9 <sub>−1.4%</sub> | 52.6 <sub>−1.7%</sub> | 51.8 <sub>−2.8%</sub> | 51.5 <sub>−3.8%</sub> | 50.4 <sub>−4.9%</sub> | 48.1 <sub>−5.7%</sub> |  |  |  |  |  |  |  |  |  |  |
| Trial removal, per MAC | 54.5 <sub>−0.3%</sub> | 54.2 <sub>−0.3%</sub> | 52.9 <sub>−1.4%</sub> | 51.9 <sub>−2.6%</sub> | 50.7 <sub>−3.7%</sub> | 48.8 <sub>−4.8%</sub> | 47.9 <sub>−5.8%</sub> | 46.2 <sub>−6.9%</sub> |  |  |  |  |  |  |  |  |  |  |
| Activation Taylor | 53.8 <sub>−1.1%</sub> | 53.4 <sub>−1.4%</sub> | 52.5 <sub>−2.5%</sub> | 52.4 <sub>−2.7%</sub> | 50.9 <sub>−3.7%</sub> | 50.2 <sub>−4.9%</sub> | 49.0 <sub>−6.0%</sub> | 49.0 <sub>−6.2%</sub> |  |  |  |  |  |  |  |  |  |  |
| Activation Taylor, per parameter | 53.8 <sub>−1.1%</sub> | 43.2 <sub>−2.6%</sub> | 41.6 <sub>−3.7%</sub> | 40.8 <sub>−4.9%</sub> | 40.3 <sub>−6.0%</sub> | 38.8 <sub>−7.0%</sub> | 38.8 <sub>−7.2%</sub> | 33.6 <sub>−9.5%</sub> |  |  |  |  |  |  |  |  |  |  |
| Weight Taylor | 55.1 <sub>−0.1%</sub> | 54.4 <sub>−0.3%</sub> | 54.3 <sub>−0.6%</sub> | 53.8 <sub>−0.6%</sub> | 53.7 <sub>−0.8%</sub> | 52.7 <sub>−0.9%</sub> | 51.2 <sub>−1.3%</sub> | 45.8 <sub>−1.5%</sub> | 44.6 <sub>−1.8%</sub> | 43.4 <sub>−2.0%</sub> | 42.2 <sub>−2.3%</sub> | 32.2 <sub>−2.3%</sub> | 26.6 <sub>−2.6%</sub> | 13.9 <sub>−2.7%</sub> | 6.2 <sub>−2.7%</sub> | 5.7 <sub>−3.1%</sub> | 2.7 <sub>−3.2%</sub> | 0.5 <sub>−3.3%</sub> |
| Weight magnitude | 54.7 <sub>−0.0%</sub> | 42.2 <sub>−0.0%</sub> | 25.8 <sub>−0.1%</sub> | 3.7 <sub>−0.1%</sub> | 0.1 <sub>−0.1%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Last layer first | 35.0 <sub>−3.5%</sub> | 34.9 <sub>−4.2%</sub> | 34.8 <sub>−4.7%</sub> | 34.7 <sub>−6.2%</sub> | 30.1 <sub>−17%</sub> | 30.2 <sub>−18%</sub> | 13.4 <sub>−21%</sub> | 13.4 <sub>−22%</sub> |  |  |  |  |  |  |  |  |  |  |
| Random 1 | 54.4 <sub>−0.1%</sub> | 42.0 <sub>−0.6%</sub> | 0.0 <sub>−0.8%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Random 2 | 54.1 <sub>−0.8%</sub> | 0.0 <sub>−1.0%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Random 3 | 53.7 <sub>−0.6%</sub> | 43.1 <sub>−2.1%</sub> | 41.5 <sub>−3.2%</sub> | 0.2 <sub>−6.7%</sub> |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

<!-- end -->

</details>
