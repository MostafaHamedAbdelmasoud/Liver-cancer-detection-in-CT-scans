# Liver Tumour Segmentation in CT Scans
 
Automatic segmentation of the liver and of liver tumours in abdominal CT scans, using 2D convolutional networks with a classical image processing pipeline for comparison.
 
Graduation project, Computer and Systems Engineering, Faculty of Engineering, Ain Shams University.
Supervised by Prof. Ahmed Hassan and Dr. Mustafa A. Elattar.
Team: Mostafa Hamed Abdelmasoud, Ahmed Ali Mohamed Ahmed, Abdullah Shaker Abdelrahman, Moamen Ahmed Mamoun.
 
## Documents
 
| Document | What is in it |
| --- | --- |
| [Liver Tumour Segmentation In CT Scans.pdf](Liver%20Tumour%20Segmentation%20In%20CT%20Scans.pdf) | The full thesis |
| [Code description and folders structure.pdf](Code%20description%20and%20folders%20structure.pdf) | Walkthrough of every notebook and folder here |
 
## Dataset
 
[3D-IRCADb-01](https://www.ircad.fr/research/data-sets/liver-segmentation-3d-ircadb-01/), 20 anonymised patient CT volumes with hepatic tumours in 75 percent of cases, in DICOM format with per structure masks.
 
## Method
 
Preprocessing with Hounsfield windowing between -200 and 500, resampling to 1mm isotropic voxels, and augmentation by random flips and translations.
 
Three deep learning variants were compared: a cascaded U-Net where one model finds the liver and a second finds tumours inside it, the same cascade with augmentation, and a direct U-Net. The classical baseline uses histogram equalisation, thresholding, erosion and contours for the liver, then SLIC superpixels for the tumours.
 
## Results
 
Intersection over Union.
 
| Approach | Liver, test | Tumour, test |
| --- | --- | --- |
| Cascaded U-Net | 88.25% | 66% |
| Cascaded U-Net with augmentation | 90.25% | |
| Direct U-Net | | 71% |
| Image processing | 78.2% | 45% |
 
The cascade scored well on the liver, but tumours near the liver boundary were cut away by the liver stage and never reached the tumour stage, so the direct model did better on tumours. Augmentation gave little improvement for a large cost in GPU time.
 
The main limitation is that 2D models lose context across slices, so the top and bottom of the liver and small lesions are often missed. Moving to 3D would need more than the 20 scans available here.
 
## Layout
 
```
Deep Learning/      Preprocessing notebooks per structure, plus Training.ipynb
Image Processing/   Classical pipeline and scoring against ground truth
Website/            Django app that wraps the trained model for upload and inference
```
 
## Tools
 
Python, TensorFlow, Keras, NumPy, Matplotlib, Django. Trained on Google Colab.
 
