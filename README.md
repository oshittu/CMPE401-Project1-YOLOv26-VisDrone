# CMPE401-Project1-YOLOv26-VisDrone
(this read me is a compilation of discourse shared throughout the ipynb file. for a more intuitive flow, please read it directly from there)

# 0 - Setup & Data Preparation
In this section, I will be integrating YOLOv26 (my main model I will compare to) and the Ultralyrics library into my Google Colab notebook. I will use the recommended VisDrone dataset to train.

YOLO26n is the pretrained, nano version of YOLOv26, which I will be using.

I will also be using T4 GPU instead of the default CPU option, in aims of increasing training efficiency.

----

From the single pass that we ran, we can recognize some valuable metrics:
* **Box(P) = 0.369** ; the model draws a box correctly 36.9% of the time
* **R (recall) = 0.216** ; the model found 21.6% of objects in the provided images
* **mAP50 (mean precision @ IoU=50%) = 0.174** ; 17.4% of the time, the model accurately locates and classifies objects (held to the standard of ≥ 50% box overlap)
* **mAP50-95 = 0.0925** when we hold the model to a higher standard of accuracy (50%-95% box overlap)

These results are pretty poor, reflecting a hugely underfit model. But they give us a good pre-baseline to compare future results to!

# 1 - Baseline Model
We will set some hyperparameters to increase model repeat-ability.
Controlling the number of images processed at once. By focusing sampling 16 images instead of all 6471 of the VisDrone dataset, the model can get a better idea of its error (weights arent so widely distributed; error correction is more focused).
* **Batch = 16**: spread weights across 16 images
* **Epochs = 30**: Use enough passes to travers the full dataset images 30 times (though in our case the passes will be repeated over the focused set of 16)
* **Seed = 42**: helps improve repeatability by controlling the "randomness" of the underlying math. 42 is a commonly used value for seeds in programming; it doesnt mean much

In contrast to the 1 epoch we just saw above, we will train yolo26n for 30 epochs.

---- 

We can already see improvements from our previous single epoch trial:
* **Box(P)** = 36.9% -> **41.4%**
* **R (recall)** = 21.6% -> **30.7%**
* **mAP50** = 17.4% -> **29.2%**
* **mAP50-95**  = 9.25% -> **16.0%**

the improvement is not very significant... but these results tell us a few things:
1. **Low Recall** (R = 30.7%) is the main issue; the model is failing to identify the grand majority of objects!
2. The model is doing a better job at identifying big, frequent objects
   * (i.e. mAP50 Car = 70.7%), 14,064 instances of car
   
   but its also doing a really poor job at identifying smaller, less frequent objects
    * (i.e. mAP50 bicycle = 7.24%) 1,287 instances of bicycle

----

# 2 - Loss Curve & Fitting Analysis

Let's take a look at the training vs validation loss plot that Ultralytics generated in the prior section.

[baseline results]
What can we take from these graphs?
### 1. Convergence Behvaiour
  * Training and Validation losses both decrease steadily across all 30 epochs. Losses decreasing = our model is learning, like we'd hoped.
    * **box_loss (bounding box iou error)** decreases from 2.48 to 2.05 (training) and 2.29 to 2.055 (validation(
    * **cls_loss (classification error)** decreases from 2.91 to 1.44 (training) and 1.99 to 1.54 (validation)
    * **l1_loss** (direct normalized box-coordinate error) drops also

### 2. Overfitting or Underfitting?
Lack of Signs of Overfitting:
- **No validation loss divergence:** `val/box_loss` (2.055) tracks downward and converges closely with `train/box_loss` (2.05) without rising, and validation mAP never degrades across the 30 epochs.

Evidence and causes of underfitting:
- **Low recall plateau:** Validation metrics begin flattening between epochs 25–30 at a modest **29.2% mAP50** and **30.7% recall**, meaning the model still misses ~69% of ground-truth objects.
- **Limited model capacity:** `YOLO26n` (2.39M parameters, 5.4 GFLOPs) is a lightweight nano architecture. While it has enough capacity for large, frequent classes (`car` = 70.7% mAP50), it lacks the representational depth to separate dense, tiny classes (`bicycle` = 7.2%, `awning-tricycle` = 10.4%).
- **Dataset complexity and input resolution:** VisDrone's 6,471 training images average ~70 small, densely packed objects per aerial frame. Downscaling high-resolution drone images to `imgsz=640` compresses distant objects into only a few pixels, losing fine spatial detail before feature extraction.

**Verdict:** The baseline model is **underfitting (high bias)**—primarily constrained by small input resolution (`640×640`) and lightweight nano model capacity rather than a lack of training epochs.

---- 

# 3 Structured Experimental Design
Through the analysis we conducted in the prior section, we can recognize that our model would benefit from the controlled modification of increasing input resolution from imgsz = 640 to 1024 (in hopes of giving the model a better shot at recognizing smaller objects, since the resolution will be higher).

We will hold every other variable constant. Let's give it a shot:
[resolution improved results]
## Result Analysis
### 1. Experimental Cycle
- **Baseline:** `yolo26n` trained for 30 epochs at `imgsz=640`, `batch=16`, `seed=42` achieved **0.292 mAP50** and **0.307 Recall**.
- **Experimental Settings (Held Constant):** Architecture (`yolo26n`), dataset (`VisDrone-DET`), epochs (`30`), batch size (`16`), optimizer/LR schedule (default), and random seed (`42`).
- **Controlled Modification:** Increased input resolution from `imgsz=640` to **`imgsz=1024`** ($2.56\times$ more pixels per image).
- **Justification:** Part II loss analysis showed the baseline was underfitting due to spatial detail loss on small aerial objects—at `640×640`, distant pedestrians and bicycles shrink to only a few pixels. Increasing resolution preserves fine spatial features before downsampling in the backbone.

### 2. Evaluation & Performance Analysis
- **Substantial Small-Object Recovery:** Raising `imgsz` to `1024` boosted **mAP50 by +41.8%** (`0.292` $\to$ `0.414`) and **mAP50-95 by +51.9%** (`0.160` $\to$ `0.243`), proving much tighter bounding-box localization on dense aerial targets.
- **Balanced Precision & Recall Gains:** Recall jumped from `0.307` to `0.406` (+9.9 percentage points), meaning the model successfully detected hundreds more small objects per validation batch that were previously invisible, while Precision simultaneously improved from `0.414` to `0.524` (+11.0 percentage points) due to clearer visual features reducing false positives.
- **Compute Trade-Off:** Higher resolution increased GPU memory usage (~13.9 GB VRAM on T4) and training time per epoch, trading higher training/inference compute for dramatically better small-object accuracy.

----

# Conclusion
Increasing input resolution to `1024×1024` directly alleviated the small-object underfitting identified in the baseline without changing model parameter count (`2.39M` parameters).
