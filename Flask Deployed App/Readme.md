# Backend-only API for Plant Disease Detection

This folder now contains the backend model service only. The frontend templates and static UI assets have been removed.

## How to run
1. Place your trained `plant_disease_model_1_latest.pt` model file in this folder.
2. Install requirements:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the Flask app:
   ```powershell
   python app.py
   ```
4. The backend exposes:
   - `GET /` - health check
   - `POST /predict` - image upload prediction endpoint

## Predict endpoint
Send a multipart/form-data POST request with field `image`.

Example using `curl`:
```powershell
curl -X POST http://127.0.0.1:5000/predict -F "image=@path\to\leaf.jpg"
```

Response:
```json
{
  "success": true,
  "predicted_index": 3,
  "predicted_class": "Apple___healthy"
}
```

## How to attach your own dataset
1. Put your images in a folder structure like this:
   ```text
   Dataset/
     Apple___healthy/
       img1.jpg
       img2.jpg
     Apple___Apple_scab/
       img1.jpg
       img2.jpg
     ...
   ```
2. Open the model training notebook or markdown in `Model/Plant Disease Detection Code.ipynb` / `Model/Plant Disease Detection Code.md`.
3. Update the dataset path if needed:
   ```python
   dataset = datasets.ImageFolder("Dataset", transform=transform)
   ```
4. Train the model, then save the weights to `plant_disease_model_1_latest.pt`.
5. Place the trained `.pt` in `Flask Deployed App/` and use the API.

## Frontend design
You can build your own frontend in Framer or any other framework. Your frontend should call `/predict` with the image file and display the JSON result.
