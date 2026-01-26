#End-to-End Chest Disease Classification using MLflow & DVC

An industry-grade End-to-End Machine Learning project that demonstrates how to build, track, version, and deploy a deep learning model for Chest Disease Classification using modern MLOps tools like MLflow and DVC.

This project is designed to mirror real-world ML engineering workflows, focusing on reproducibility, experiment tracking, data versioning, and deployment readiness — not just model training.

#Problem Statement

Build a robust deep learning system that can:

Accurately classify chest X-ray images

Track experiments and model performance

Maintain reproducibility across experiments

Be easily deployed for real-world inference

#Solution Overview

This project implements a complete Machine Learning lifecycle, including:

Data ingestion from remote sources

Data validation and preprocessing

Deep learning model training

Experiment tracking with MLflow

Data and model versioning using DVC

Deployment-ready inference pipeline

Each component is modular, scalable, and configurable

#End-to-End ML Pipeline

The system follows a structured pipeline approach:

Data ingestion and version control

Data validation to ensure quality and consistency

Image preprocessing and transformation

Deep learning model training

Experiment tracking with MLflow

Model evaluation and selection

Deployment-ready REST API for inference

#Experiment Tracking with MLflow

MLflow is used to:

Log hyperparameters

Track training metrics

Store model artifacts

Compare multiple experiment runs

This ensures full transparency, traceability, and reproducibility of all experiments

#Data & Model Versioning with DVC

DVC enables:

Version control for large datasets

Reproducible pipelines

Easy collaboration

Reliable experiment rollback

Every dataset and model version can be reproduced at any time

#Deployment & Inference

The trained model is exposed through a Flask-based REST API, enabling:

Real-time predictions

Easy integration with frontend or other services

Smooth transition from development to production

#Technology Stack

Programming Language: Python

Deep Learning: TensorFlow, Keras

MLOps: MLflow, DVC

Backend: Flask

Data Handling: NumPy, Pandas

Visualization: Matplotlib, Seaborn

Configuration: YAML
