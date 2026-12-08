# Fashion AI Project - Dataset Setup Guide

## Dataset Directory Structure

```
datasets/
├── DeepFashion2/
│   ├── img_highres/          ← Place high-resolution images here
│   ├── annotations/          ← Place annotation JSON files here
│   │   ├── train.json
│   │   ├── val.json
│   │   └── test.json
│   └── preprocessed/         ← Created by preprocessing script
│
├── FashionIQ/
│   ├── images/               ← Place all images here
│   ├── captions/             ← Place caption files here
│   │   ├── train_captions.json
│   │   └── val_captions.json
│   └── preprocessed/         ← Created by preprocessing script
│
└── Polyvore/
    ├── images/               ← Place outfit images here
    ├── metadata/             ← Place metadata files here
    │   ├── outfits.json
    │   └── items.json
    └── preprocessed/         ← Created by preprocessing script
```

---

## 1. DeepFashion2 Dataset

### Option A: Official Download (Recommended)
1. Visit: https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion2.html
2. Fill out the license agreement form
3. You will receive a download link via email
4. Download `deepfashion2.zip` (contains `img_highres/` and `annos/`)
5. Extract to `datasets/DeepFashion2/`

### Option B: Smaller Subset (For Testing)
1. Visit: https://github.com/switchablenorms/DeepFashion2
2. Download the Consumer-toShop subset (smaller, ~1GB)
3. Extract images to `datasets/DeepFashion2/img_highres/`
4. Extract annotations to `datasets/DeepFashion2/annotations/`

### Dataset Contents
- **491K diverse images** across 13 categories
- **873K clothing items** with rich annotations
- Categories: short/long sleeve top, out/in shirt, shorts, trousers, skirt, dress, outer, shorts/pants

### Preprocessing
```bash
python scripts/preprocess_deepfashion2.py --data-root datasets/DeepFashion2
```

---

## 2. FashionIQ Dataset

### Download
1. Visit: https://github.com/XiaoxiaoGu/FashionIQ
2. Follow the instructions in the README
3. Download from: https://www.dropbox.com/s/mo40k187bfbk34v/fashioniq.zip
4. Extract to `datasets/FashionIQ/`

### Dataset Contents
- **44,434 clothing items** from Amazon
- **77,284 relative captions** (3 captions per item on average)
- Categories: dress, shirt, toptee, shorts
- Triple format: (reference_image, candidate_image, relative_caption)

### Preprocessing
```bash
python scripts/preprocess_fashioniq.py --data-root datasets/FashionIQ
```

---

## 3. Polyvore Outfit Dataset

### Download
1. Visit: https://github.com/xthan/polyvore-outfits
2. Download from one of the provided mirrors
3. Or use: https://drive.google.com/file/d/1wobGlf4oL3EhVhKz_g8hfJXZmpbOYB2d/view
4. Extract to `datasets/Polyvore/`

### Dataset Contents
- **365K outfits** with compatible items
- **68K outfit images**
- Categories: tops, bottoms, shoes, bags, accessories
- Outfit compatibility labels

### Preprocessing
```bash
python scripts/preprocess_polyvore.py --data-root datasets/Polyvore
```

---

## Quick Start (After Download)

```bash
# 1. Activate environment
venv\Scripts\activate

# 2. Run all preprocessors
python scripts/preprocess_deepfashion2.py
python scripts/preprocess_fashioniq.py
python scripts/preprocess_polyvore.py

# 3. Verify datasets
python scripts/verify_datasets.py
```
