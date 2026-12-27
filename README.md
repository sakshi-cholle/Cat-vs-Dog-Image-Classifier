# Cat vs Dog Image Classification System

## Project Objective
This project is an end-to-end deep learning application that classifies images of cats and dogs using a Convolutional Neural Network (CNN). It includes a training script, a Flask backend API, and a React frontend.

## Architecture
Dataset -> CNN Training (TensorFlow/Keras) -> Saved Model (.h5) -> Flask API -> React Frontend -> Prediction Result (Cat/Dog)

## Technologies Used
- **AI/ML:** Python, TensorFlow, Keras, NumPy, Matplotlib
- **Backend:** Flask, Flask-CORS
- **Frontend:** React.js, Axios, CSS3
- **Dataset:** Kaggle Cats vs Dogs Dataset

## Directory Structure
```
cat-dog-classifier/
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── model.h5 (generated after training)
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── App.js
│   │   ├── App.css
│   │   └── index.js
│   └── package.json
├── training/
│   └── train_model.py
└── README.md
```

## Setup & Installation

### 1. Dataset Download
1. Download the dataset from [Kaggle Cats vs Dogs](https://www.kaggle.com/datasets/salader/dogs-vs-cats).
2. Extract the dataset.
3. Organize your folders like this for the training script:
   ```
   data/
   ├── train/
   │   ├── cats/
   │   └── dogs/
   └── test/
       ├── cats/
       └── dogs/
   ```

### 2. Training the Model
1. Navigate to the `training/` directory.
2. Install dependencies: `pip install tensorflow matplotlib`
3. Update the `base_dir` path in `train_model.py` to point to your dataset.
4. Run: `python train_model.py`
5. After training, move the generated `model.h5` to the `backend/` folder.

### 3. Backend Setup
1. Navigate to the `backend/` directory.
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `python app.py` (Server starts on http://localhost:5000)

### 4. Frontend Setup
1. Navigate to the `frontend/` directory.
2. Install dependencies: `npm install`
3. Run: `npm start` (App starts on http://localhost:3000)

## Workflow
1. **Training:** The CNN model is trained on thousands of cat and dog images using data augmentation to improve accuracy.
2. **API:** The Flask server loads the trained model and exposes a `/predict` endpoint.
3. **UI:** The user uploads an image via the React interface, which sends it to the API.
4. **Prediction:** The API processes the image and returns a JSON response with the label and confidence.

## Future Enhancements
- Deploy the model to the cloud (AWS/GCP/Heroku).
- Use a larger dataset or Transfer Learning (VGG16/ResNet) for higher accuracy.
- Add support for multiple classes (e.g., different dog breeds).
