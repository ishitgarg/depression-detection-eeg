# EEG-Based Depression Detection using Machine Learning and Deep Learning

## Overview

An EEG-based depression detection system that compares Support Vector Machine (SVM) and Convolutional Neural Network (CNN) models for classifying depression-related brain activity. The application includes data preprocessing, feature extraction, model training, performance evaluation, visualization, and prediction through a Tkinter-based graphical user interface.

## Features

* EEG dataset upload through GUI
* Automated preprocessing and feature extraction
* Support Vector Machine (SVM) classification
* Convolutional Neural Network (CNN) classification
* Confusion matrix visualization
* Performance comparison graphs
* Prediction on unseen EEG samples
* Trained model saving and loading
* User-friendly Tkinter-based desktop application

## Application Screenshots

### Main GUI Window

![GUI Main Window](images/gui-main-window.png)

### Prediction Output

![Prediction Output](images/prediction-output.png)

## Technology Stack

* Python
* TensorFlow / Keras
* Scikit-learn
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Tkinter

## Project Workflow

1. Upload EEG dataset
2. Preprocess EEG signals
3. Extract relevant features
4. Train SVM classifier
5. Train CNN classifier
6. Evaluate model performance
7. Visualize confusion matrices and metrics
8. Predict depression status for new EEG samples

## Performance

| Model | Accuracy | Precision | Recall | F1-Score |
| ----- | -------- | --------- | ------ | -------- |
| SVM   | 67.54%   | 33.77%    | 50.00% | 40.31%   |
| CNN   | 96.77%   | 97.31%    | 95.35% | 96.25%   |

The CNN model significantly outperformed the traditional SVM classifier, demonstrating the effectiveness of deep learning for EEG-based depression detection.

## Project Report

A detailed technical report describing the methodology, CNN architecture, SVM implementation, evaluation metrics, and experimental results is included in the repository:

* **EEG_Depression_Detection_Report.pdf**

## Author

**Ishit Garg**

* B.Tech Computer Engineering, Thapar Institute of Engineering and Technology
* LinkedIn: [www.linkedin.com/in/ishit-garg-](http://www.linkedin.com/in/ishit-garg-)
