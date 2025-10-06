Project Overview

This project focuses on transfer learning using multiple EfficientNet architectures (B0–B4) implemented in PyTorch for image classification. It provides a structured approach to train, evaluate, and compare models across various configurations, including different datasets, epochs, and dropout rates, while tracking experiments using TensorBoard.

The workflow is designed to emphasize modularity, reproducibility, and scalability, making it suitable for both academic and practical applications in computer vision.

Key Features
	•	Modular Training and Evaluation Pipelines: Clean, reusable functions for training, testing, and model management.
	•	Unified Model Creation: A single create_effnet() function dynamically generates EfficientNet variants (B0–B7) with customizable dropout and configuration settings.
	•	Comprehensive Experiment Tracking: Integrated TensorBoard logging for loss, accuracy, and performance metrics.
	•	Model Checkpointing: Automated saving of model weights along with test loss and accuracy for later analysis.
	•	Dynamic Best Model Selection: Automatically identifies and loads the best-performing model based on evaluation metrics.
	•	Result Visualization: Displays predictions on randomly selected test images for qualitative evaluation.

This repository demonstrates a practical, end-to-end workflow for applying transfer learning in PyTorch, suitable for research, education, and production experimentation.