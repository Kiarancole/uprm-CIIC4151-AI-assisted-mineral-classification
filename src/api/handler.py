import os 
import base64
import io
from PIL import Image

import torch
from fastapi import HTTPException
from pydantic import BaseModel
from torchvision.models import efficientnet_b0
from torchvision import datasets, transforms

from model.models import build_model


class MineralImage(BaseModel):
    uploaded_image: bytes

class ModelHandler:

    def __init__(self):
        self.model = None
        self.is_loaded = False

    def load_model(self):

        some_path_todo = os.path.join("best_model.pt")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(device)

        # TODO load model here and set self.model
        self.model = efficientnet_b0
        self.model = build_model("efficientnet_b0", num_classes=5).to(device)
        self.model.load_state_dict(torch.load(some_path_todo, weights_only=True, map_location=device))
        self.model.eval()

        self.is_loaded = True
        # TODO maybe add the matching values to the minerals here


    def predict_mineral(self, image_package: MineralImage):

        decoded_image = self.check_encoding(image_package.uploaded_image)

        image = Image.open(io.BytesIO(decoded_image))
        transform = transforms.Compose([
            transforms.PILToTensor()
        ]) 

        image_tensor = transform(image)
        image_tensor = image_tensor.to(torch.device("cpu"), non_blocking=True)
        print(type(self.model))
        result = self.model(image_tensor.float().unsqueeze(0))
        # ???????????????? foul magic

        probability = torch.softmax(result, dim=1).cpu().detach().numpy()[0].tolist()
        probability_number = max(probability)
        prediction = probability.index(probability_number)

        # TODO match prediction to the correct value for the class (right mineral per position/number)
        return {'result': prediction,
                'probability': probability_number,
                }

        # TODO call model to predict stuff post processing/checking image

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