# Does a score certificate save time over cached, batched validation?

## Task and split

Test whether the first checkpoint reaching a held-out accuracy threshold can be identified sooner in incremental few-shot classification. A checkpoint is available after **each labeled example** following one example per class. Stream labels are known in advance and the training path does not depend on the decision, so every arm may compute ahead inside a block. All speculation is paid. The deliverable is the first crossing index, not serialization of the weights. This is a short frozen-feature head workload. It does not time training through an encoder.

Use [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009) and [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip) (Le and Yang), with [ResNet-18 V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [ResNet-50 V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) ImageNet weights. Pin SHA-256 in features.py. No redistribution of images, labels, descriptors or weights. The pretrained source and Tiny ImageNet have related classes and may share images. These corpora were also used in earlier work. This study checks new workloads and draws, without claiming independent corpora or unseen-class transfer.

Within each corpus select 30 training and 10 disjoint development images per class from the training split with seed 71077. After publication of the pilot freeze select 40 per class from the CIFAR test or Tiny validation split with seed 71078. Use frozen pooled descriptors of width 512 or 2,048 on crop-free bilinear 112 by 112 images. This transform is specific to the study. Record feature fingerprints, extraction times and the device. Extract once per panel and model with batch 128 on MPS. If MPS fails, record the interruption and regenerate that complete model's panels on the CPU before using results. Never choose a device by outcomes.

## Learning and eligibility

Draw one support per class. Subtract the mean of these initial embeddings and normalize individual centered vectors to unit length. Update a single class sum with each new unit vector and normalize the sum to get the class direction. Zero vectors remain zero. The integer serving representation scales each normalized query and direction by 255, rounds half away from zero and clips to ±63. Dot products fit exactly in float32 including partial sums. Lower class index wins ties.

Select 24 additional training items per class. Mixed globally shuffles them. Burst visits a shuffled list of classes three times with eight consecutive samples per class per visit. The split is common across encoders and the two arrival orders use the same initial and eventual per-class support membership. This contrasts isolated and repeated updates. A head's target is its initial correct count plus a frozen improvement, capped at panel size. Development seeds 71201–6 determine that improvement as floor(60% of the median final-minus-initial count), at least one. Transfer the improvement by multiplying it by four. The initial count is measured and charged in every attempt. Full audit paths do not feed back into measured decisions.

## Methods

All methods maintain a full score cache at measured checkpoints. Block is a strong incremental control. It multiplies upcoming class vectors against the panel in a single matrix call, changes only one score column per update and counts outrankers incrementally. Only examples of the changed class require comparing against every rival again. The method checks every model in time order, returning the first crossing. This avoids a full network or score-table pass at every checkpoint.

Winner keeps one wrong winner per error. A witness remains valid before either that rival or the truth changes. Envelope uses **all** wrong rivals. For each miss take the earlier of the truth's next update and the latest next update of an outranking rival, putting absent updates beyond the horizon. Assign zero to current hits. Before the target-th smallest expiry the target is unreachable. Both rules jump directly to the expiry, training all intervening updates but scoring just the newest state of each touched class. If a jump falls below a tuned cutoff, switch permanently to Block. LateBlock, LateWinner and LateEnvelope omit an initial prefix chosen to preserve all pilot first hits. Specifically start at the earliest successful pilot crossing, or at one with no pilot hit. Late variants share that first start and must still train the entire prefix. These are relaxed controls and can miss the exact first crossing.

## Pilot forecasts and timing

Before real extraction publish the reviewed design. On development paths separately tune regular and late Block widths among 32, 128, 256 by mean elapsed head time across six starts. Give Winner and Envelope the winning block width and each its own best jump cutoff among 32, 96, 256. Within each stage randomize candidate order with seed 74411. Use the measured ratio of means to predict percentage savings of Envelope against the faster of Block and Winner at each start regime. Recommend Envelope if the prediction reaches 3%. This is a simple empirical transfer test to panels four times as large. Report signed errors and recommendation accuracy at the 3% point threshold. Preserve failed forecasts. Freeze all pilot outcomes, recommendations and code fingerprints publicly before accessing evaluation features.

Use 18 new matched seeds 72100–17 per cell and all six methods. Balance method order with three randomized Williams squares. Alternate stream order by seed. Pay for the generation of each support schedule once per arm using its common recorded duration, and time C++ setup, centering, normalization, training, scoring, certificate work and speculative updates through the decision. Include head arrays and common support transformations, even for unused support items. Exclude teardown, Python orchestration, compilation, loading cached inputs, reference audit and file output. Use single-thread CPU Accelerate. Give a second clock including the entire recorded extraction pipeline per attempt and report pilot cost separately. This secondary estimate treats the archived extraction work as a fresh charge. Never attribute the head-only speedup to the encoder.

Require every measured count and first passing index (including no hit) to agree with a separate full-length Block trajectory when interpreted from the same monitoring start. Late indices are also compared with the original first crossing. The audit shares code and the same score model, so it is supplemented by direct independent int64 argmax checks on synthetic paths. Any mismatch blocks a claim. No outlier deletion or replacement. Save timing blocks including failed runs and document interruptions.

## Decisions

Use total charged time per success with failed attempts in the numerator. Primary contrasts are Envelope versus Block and Winner and LateEnvelope versus LateBlock and LateWinner in each of eight cells. Use 50,000 paired whole-start bootstrap draws with PCG64 seed 72009 and two-sided 99.85% percentile intervals, rounding outward. Treat undefined draws as unbounded, with 4.8% nominal Bonferroni family error for 32 contrasts. These intervals measure seed and run variability on a shared panel and host. A win requires at least 15 full-grid Block successes of 18, no lost successes at the same start, at least 3% point savings and a positive lower endpoint. A cell passes a regime only if both its comparisons pass. A general win requires all eight full-grid cells. Report both workload orders, all controls and late-start losses regardless of outcomes. Do not tune after opening evaluation.

## Rebuild

Run from this directory on Apple silicon, macOS 15+, Python 3.12, NumPy, PyTorch, Pillow and clang++. Use new directories and the original filenames in features.py. Keep local archives and the two weights outside Git. Use one thread for OMP, vecLib and OpenBLAS. For each matching dataset and depth run the first command below, then run development once. Repeat extraction for evaluation after the freeze, followed by evaluation once.

~~~sh
python features.py develop DATASET DEPTH ARCHIVE WEIGHTS_DIR DIR/DATASET-DEPTH-develop.npz
python study7.py develop DIR fresh-pilot.json
python features.py evaluate DATASET DEPTH ARCHIVE WEIGHTS_DIR DIR/DATASET-DEPTH-evaluate.npz
python study7.py evaluate DIR fresh-runs.jsonl --freeze fresh-pilot.json
~~~

Use the archived pilot for the original choices where fingerprints match. A fresh run can have different features across devices or versions and timing-dependent choices.
