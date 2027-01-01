---
title: Which channels go
---

A layer can be wider on one side than on the other. When it goes, the layers next to it no longer fit, and the wider side must drop channels. Five width scorers choose them here, before fine-tuning.

## What stands out

- **The aligned choice keeps the most quality:** 20.7% on average over 58 removals, against 15.4% with random channels. It is best on every detector and beats each other scorer in 37 to 45 of the 58.
- **Why:** the channels that stay move into the places of the removed layer's output, in order. The aligned choice asks what each channel costs in its new place, and picks them as a set. The others rate each channel alone.
- **In a whole run ranked by trial removal, the choice hardly comes up.** Down to 10% fewer parameters, YOLOv5nu never has channels to choose and YOLOv8n once.
- **In the library** it is `WidthActivationImportance`, which the `main.py` of every example uses. Without a `width_importance`, `DepthPruner` falls back to weight Taylor.

## One removal at a time

Each removal that must drop channels is tried alone on the untouched model, for the three MobileNets and the four small detectors, with the data of the [CNNs](cnns.md#models-and-data) and of [YOLO](yolo.md#models-and-data). On the calibration data, 66 of the 124 leave less than 2% of the quality whichever channels go. The averages cover the other 58. On the CNNs, even those break the model with every scorer.

![Bars for the CNNs, four small detectors and all 58 removals together: the quality that is left with each of the five width scorers. The aligned choice leaves the most in every column.](../../../../public/benchmarks/figures/channels.svg)

<details>
<summary>The same numbers as a table, and how often each scorer beats random channels</summary>

The number of removals is in brackets.

<!-- channels: one removal -->

| Width scorer | CNNs (10) | YOLOv5nu (9) | YOLOv8n (11) | YOLO11n (13) | YOLO26n (15) | All (58) | Better than random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Activation Taylor, aligned | **3.7** | **17.1** | **22.9** | **28.2** | **26.0** | **20.7** | 45 of 58 |
| Activation Taylor, one by one | 2.5 | 14.3 | 20.8 | 25.6 | 20.5 | 17.6 | 41 of 58 |
| Weight Taylor | 1.6 | 14.9 | 17.8 | 26.9 | 18.2 | 16.7 | 35 of 58 |
| Weight magnitude | 1.8 | 12.2 | 18.3 | 23.5 | 18.5 | 15.7 | 31 of 58 |
| Random | 1.0 | 12.9 | 17.9 | 23.2 | 17.8 | 15.4 |  |

<!-- end -->

</details>

<details>
<summary>Whole runs with each width scorer</summary>

mAP50–95 in %, averaged over the sizes down to 10% fewer parameters and over the first 8 removals. Trial removal ranks the groups, and only the width scorer differs. Over 8 removals, the five averages lie within 0.7 mAP.

<!-- channels: whole runs -->

| Width scorer | YOLOv5nu, to 10% smaller | YOLOv5nu, 8 removals | YOLOv8n, to 10% smaller | YOLOv8n, 8 removals |
| --- | ---: | ---: | ---: | ---: |
| Activation Taylor, aligned | **21.3** | 16.5 | 23.0 | 17.0 |
| Activation Taylor, one by one | **21.3** | **16.6** | 23.0 | **17.1** |
| Weight Taylor | **21.3** | 16.3 | 23.0 | 16.6 |
| Weight magnitude | **21.3** | 15.9 | **23.1** | 17.0 |
| Random | **21.3** | 15.9 | **23.1** | 16.8 |

<!-- end -->

</details>

## Signed sums or absolute values

The aligned choice adds what each channel costs with its sign, under either [kernel](yolo.md#two-kernels-of-activation-taylor). The default score adds absolute values, so another set of channels can score lower than the chosen one. Is that a loss? Here is every removal alone, on the untouched detector:

| Channels that stay | YOLOv5nu (9) | YOLOv8n (11) | YOLO11n (14) | YOLO26n (15) |
|---|---:|---:|---:|---:|
| Aligned, by signed sums | **6.2** | **9.5** | **11.5** | **11.4** |
| Aligned, by absolute values | 5.8 | 8.9 | 11.3 | 11.3 |
| One by one | 5.4 | 8.4 | 9.8 | 9.2 |

- **Values:** mAP50–95 in %, averaged over the removals in brackets. Those that leave less than 1% mAP on the calibration data whichever channels stay are left out.
- **Signed sums keep more on all four,** and absolute values take 3 to 8 times as long to measure.
- **The score hardly suffers.** At the chosen channels it is 2 to 3% above the lowest possible one in the median, and 8% at most. Over 8 removals both ways take out the same groups, and their mean mAP differs by 0.1 at most.
- **Recorded** with an earlier version of the example, with the same numbers of images as above.

## Run it

```bash
bash examples/Yolov/run_channels.sh
bash examples/cnns/run_channels.sh
```

[All settings](run.md#a-part-of-it)
