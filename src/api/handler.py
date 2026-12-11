import os 
import base64
import io
from PIL import Image

import torch
from fastapi import HTTPException
from pydantic import BaseModel
from torchvision.models import efficientnet_b0
from torchvision import datasets, transforms

from model.final_model import load_final_model
from model.models import build_model

preds = {'predictions': 
         [{'mineral': 'azurite', 'confidence': 0.9917327533145905, 'group': 'medium'}, 
          {'mineral': 'malachite', 'confidence': 0.0022617168252232543, 'group': 'medium'}, 
          {'mineral': 'pyrite', 'confidence': 0.0018029025672341074, 'group': 'low'}], 
          'low_confidence': False, 'threshold': 0.6551566396847271, 'background_removed': None}

# TODO change model save file to new model save .pt
MODEL_SAVE_FILE = ""

# TODO ensure this is working with 'big' model
MODEL_ATTRIBUTE_COUNT = 15

# TODO MAKE SURE MINERALS ARE IN CORRECT ORDER EQUAL TO MODEL TRAIN
MINERALS_BY_PRIORIITY = [
    "Baryte",
    "Beryl",
    "Copper",
    "Flourite",
    "Quartz",
    "Azurite",
    "Malachite",
    "Smithsonite",
    "Cerussite",
    "Pyromorphite",
    "Wulfenite",
    "Calcite",
    "Gypsum",
    "Hematite",
    "Pyrite",
]

MINERALS_ALPHABETICAL = [
    "Azurite",
    "Baryte",
    "Beryl",
    "Calcite",
    "Cerussite",
    "Copper",
    "Fluorite",
    "Gypsum",
    "Hematite",
    "Malachite",
    "Pyrite",
    "Pyromorphite",
    "Quartz",
    "Smithsonite",
    "Wulfenite",
]

class MineralImage(BaseModel):
    uploaded_image: bytes

class ModelHandler:

    def __init__(self):
        self.model = None
        self.is_loaded = False

    def load_model(self):

        model_save_path = os.path.join(MODEL_SAVE_FILE)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(device)

        self.model = load_final_model(model_save_path)

        # self.model = efficientnet_b0
        # self.model = build_model("efficientnet_b0", num_classes=MODEL_ATTRIBUTE_COUNT).to(device)
        # self.model.load_state_dict(torch.load(model_save_path, weights_only=True, map_location=device))
        # self.model.eval()

        self.is_loaded = True


    def predict_mineral(self, image_package: MineralImage):

        decoded_image = self.check_encoding(image_package.uploaded_image)

        image = Image.open(io.BytesIO(decoded_image))
        # transform = transforms.Compose([
        #     transforms.PILToTensor()
        # ]) 

        # image_tensor = transform(image)
        # image_tensor = image_tensor.to(torch.device("cpu"), non_blocking=True)
        # result = self.model(image_tensor.float().unsqueeze(0))
        # # ???????????????? foul magic

        # probability = torch.softmax(result, dim=1).cpu().detach().numpy()[0].tolist()
        # probability_number = max(probability) # returns highest result probability

        self.prediction = self.model.predict(image)

        mineral_name, probability = self.get_highest_prob(self.prediction)

        print(self.prediction)

        # prediction_index = probability.index(probability_number) # returns the index position of highest prob
        # mineral_name = MINERALS_ALPHABETICAL[prediction_index]

        # TODO match prediction to the correct value for the class (right mineral per position/number)
        return {
                'most_likely_mineral': mineral_name,
                'confidence': probability,
                'raw_predictions':self.prediction
                }

    @staticmethod
    def get_highest_prob(prediction):
        highest = 0
        mineral_name = ''
        for mineral in prediction['predictions']:
            mineral_prob = mineral['confidence']
            if mineral_prob > highest:
                highest = mineral_prob
                mineral_name = mineral['mineral']

        return mineral_name, highest


    @staticmethod
    def check_encoding(base64_image: bytes):
        try:
            result = base64.b64decode(base64_image)
        except Exception as error:
            raise HTTPException(
                status_code = 400,
                detail = "incorrectly encoded image file",
                error = str(error), 
            )

        return result




model_obj = ModelHandler()