import numpy as np
from sentence_transformers import SentenceTransformer
from PIL import Image

class SentenceVectorizer():
    def __init__(self, filename=None, dim=512, eps=1e-9):
        # Use filename as legacy param, but load natively from HuggingFace cache
        self.dim = dim
        self.eps = eps
        self.model = None

    def load(self, filename=None):
        # Initialize the CLIP multimodal Artificial Neural Network
        self.model = SentenceTransformer('clip-ViT-B-32')
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, text):
        '''
        Embeds a text situation using the CLIP neural network
        '''
        if self.model is None:
            return np.array([])
        
        vec = self.model.encode([text])[0]
        vec = vec / (np.linalg.norm(vec) + self.eps)
        return vec
    
    def encode_image(self, img_path):
        '''
        Embeds a raw image using the same CLIP neural network space
        '''
        if self.model is None:
            return np.array([])
        
        img = Image.open(img_path)
        vec = self.model.encode([img])[0]
        vec = vec / (np.linalg.norm(vec) + self.eps)
        return vec

    def encode_images(self, images):
        '''
        Batch-embeds a list of PIL Images using CLIP, vastly outperforming sequential CPU calls
        '''
        if self.model is None or not images:
            return np.array([])
            
        vecs = self.model.encode(images)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + self.eps
        vecs = vecs / norms
        return vecs
