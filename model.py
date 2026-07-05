
from flask import Flask, request, render_template
from facenet_pytorch import MTCNN, InceptionResnetV1
from torchvision import transforms
from PIL import Image
import os
import torch

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
MODEL_DIR = "models"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    keep_all=False,
    device=device
)

facenet = InceptionResnetV1(
    pretrained='vggface2'
).eval().to(device)

def preprocess_image(path):
    image = Image.open(path).convert('RGB')
    face = mtcnn(image)
    if face is None:
        return None
    return face.unsqueeze(0).to(device)

def cosine_similarity(embedding1, embedding2):
    embedding1 = embedding1 / torch.norm(embedding1)
    embedding2 = embedding2 / torch.norm(embedding2)
    return torch.dot(embedding1.squeeze(), embedding2.squeeze()).item()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/compare', methods=['POST'])
def compare_faces():
    try:
        if 'image1' not in request.files or 'image2' not in request.files:
            return "Both images must be uploaded.", 400

        image1 = request.files['image1']
        image2 = request.files['image2']

        img1_path = os.path.join(UPLOAD_FOLDER, image1.filename)
        img2_path = os.path.join(UPLOAD_FOLDER, image2.filename)

        image1.save(img1_path)
        image2.save(img2_path)

        img1 = preprocess_image(img1_path)
        img2 = preprocess_image(img2_path)

        embedding1 = facenet(img1)
        embedding2 = facenet(img2)

        similarity_score = cosine_similarity(embedding1, embedding2)
        threshold = 0.4
        result_label = "MATCHED! SAME PERSON" if similarity_score >= threshold else "NOT MATCHED! DIFFERENT PEOPLE"

        return render_template(
            'result.html',
            image1_url=f"/{img1_path}",
            image2_url=f"/{img2_path}",
            similarity_score=f"{similarity_score:.2f}",
            result_label=result_label
        )

    except Exception as e:
        return f"Error: {e}", 500

if __name__ == '__main__':
    app.run(debug=True, port=5002)
