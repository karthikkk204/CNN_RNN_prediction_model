# Game Genre Predictor

A machine learning web application that predicts the primary genre of a video game based on its description.

## Features
- Predicts game genres using both CNN and RNN models
- Simple and intuitive web interface
- Model performance comparison

## Setup
1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the application:
   ```
   streamlit run app.py
   ```

## Project Structure
- `app.py`: Main Streamlit application
- `data_preprocessing.py`: Data loading and preprocessing
- `models.py`: Model architectures
- `train.py`: Model training and evaluation
- `utils.py`: Utility functions
- `requirements.txt`: Project dependencies
