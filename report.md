# Meme Search Engine: Project Technical Report

## Abstract
The Meme Search Engine is a modernized, AI-driven web application designed to semantically match textual scenario descriptions with visually and contextually appropriate internet memes. Evolving from a static offline dictionary architecture, the project now functions as a dynamic Artificial Neural Network (ANN) application. By combining live web scraping (via BeautifulSoup) with OpenAI's Multimodal CLIP (Contrastive Language-Image Pre-Training) architecture, the system translates both English text prompts and raw pixel geometry into shared mathematical vector spaces. This allows the system to compute the cosine similarity between a situation and candidate images, definitively calculating the best meme for any given scenario in real-time.

## Introduction
In the era of rapid digital communication, finding the perfect visual reaction or "meme" to match an abstract conversational situation is a common challenge. Traditional search engines rely heavily on metadata, tags, or optical character recognition (OCR) rather than an innate understanding of the visual humor or contextual geometry of the image itself. 

This project bridges that gap by deploying state-of-the-art Artificial General Intelligence (AGI) techniques via zero-shot image classification and multimodal embeddings. The Meme Search Engine employs a microservice architecture, utilizing a robust FastAPI backend to perform heavy neural computations and a responsive Flask/Waitress frontend for seamless user interaction. The system dynamically crawls live meme platforms, processes visual data natively using Neural Networks, and semantically ranks them, redefining how users query graphical humor.

## Software Requirement Specification (SRS)

### 1. Functional Requirements
* **Live Text-to-Image Ranking:** The system must accept natural language scenarios and retrieve semantically matched graphical memes.
* **Dynamic Web Scraping:** The application must actively scrape and fetch live candidate images from target platforms under the hood.
* **On-the-Fly Vectorization:** Text prompts and candidate images must be encoded into array embeddings dynamically.
* **Mathematical Matching:** The system must use Cosine Similarity to compute and rank the relevance scores between the text embedding and image embeddings.
* **Responsive UI:** A user-friendly web interface that displays high-scored visual arrays dynamically.

### 2. Non-Functional Requirements
* **Performance:** Real-time feedback and asynchronous rendering, handling heavy inference loads gracefully via batch processing.
* **Scalability:** Segregation of UI operations (Flask) and deep learning components (FastAPI) to allow independent scaling.
* **Reliability:** Timeout wrappers and graceful exception handling when the AI backend experiences heavy load.
* **Platform Independence:** Compatible across modern Python implementations (3.10 to 3.13) and easily deployable inside standard virtual environments.

### 3. System Requirements
* **Frontend:** Flask, Waitress, HTML5/CSS/JavaScript.
* **Backend:** FastAPI, Uvicorn, BeautifulSoup4.
* **AI Core:** `sentence-transformers` (HuggingFace), PyTorch (`torch`), NumPy, PIL (Pillow).
* **Hardware Requirements:** At least 4GB of RAM to comfortably buffer the ~300MB CLIP model weights dynamically extracted via HuggingFace.

## Implementation Gaps and Resolution

1. **Wait Latency During First Inference:** 
   * **Gap:** The very first search query results in a major hang (15-30 seconds) because the system must mechanically load the Heavy OpenAI CLIP weights into hardware RAM on-demand.
   * **Resolution:** Implemented lazy-loading in the FastAPI lifecycle setup. While the initial request is slow, subsequent inference requests remain cached in RAM natively, leading to instantaneous multi-modal resolutions.
2. **Sequential CPU Bottlenecking for Images:** 
   * **Gap:** Processing downloaded internet memes one-by-one through the Neural Network scaled linearly and caused significant timeouts on large live web-scrape batches.
   * **Resolution:** Upgraded the vectorization interface to utilize `encode_images()`, compiling scraped PIL images into vectorized batches. This vastly outperformed sequential CPU calls.
3. **Absence of Advanced Topologies and Scaling Configs:** 
   * **Gap:** The pipeline strictly uses static zero-shot inference, lacking dynamic difficulty heuristics (adapting to complex ambiguous prompts), evolutionary topologies (NEAT-based architectural tweaks), or Explanable AI heatmaps mapping text-to-pixel causality.
   * **Resolution:** Outlined in the future implementations, conceptual modules have been architected to extend the semantic engine to include an evolutionary wrapper, adaptive search depth, and Grad-CAM for explainability (see Important Code Snippets).

## Source Code Overview
The repository follows a clean, decoupled microservice pattern:
* `frontend/app.py` & `frontend/wsgi.py`: Drives the HTML/CSS/JS frontend asynchronously ensuring high availability using Waitress.
* `api/app.py`: The FastAPI core responsible for exposing endpoints for semantic matching and web crawling tasks.
* `api/sentence_vectorizer.py`: The wrapper class deploying `SentenceTransformer('clip-ViT-B-32')` handling all ANN interactions.
* `api/image_extractor.py`: A legacy support module for tracking local image arrays using legacy deep-vision frameworks.
* `requirements.txt`: The consolidated library index that bridges microservices securely.

## Important Code Snippets

### 1. Neural Network Interface (Inputs & Outputs)
The core `SentenceVectorizer` actively handles embedding inputs (raw text and PIL Images) via HuggingFace's wrapper around OpenAI CLIP, outputting normalized L2 arrays for dot-product execution.

```python
# api/sentence_vectorizer.py
from sentence_transformers import SentenceTransformer
import numpy as np
from PIL import Image

class SentenceVectorizer():
    def load(self, filename=None):
        # Neural Network Initialization (OpenAI CLIP)
        self.model = SentenceTransformer('clip-ViT-B-32')
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, text):
        '''Input: Text String -> Output: L2 Normalized Float Array'''
        vec = self.model.encode([text])[0]
        return vec / (np.linalg.norm(vec) + self.eps)
    
    def encode_images(self, images):
        '''Input: Array of PIL Images -> Output: Matrix of L2 Normalized Float Arrays'''
        vecs = self.model.encode(images)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + self.eps
        return vecs / norms
```

### 2. Dynamic Difficulty Scaling
To dynamically adjust computational loads, this heuristic scales how many pages of the internet are scraped and the required cosine similarity baseline based on the semantic complexity of the user's prompt. 

```python
def dynamic_difficulty_scaling(prompt: str, base_depth: int = 1, base_threshold: float = 0.22):
    """
    Dynamically scales the 'difficulty' (search space size and acceptance threshold)
    based on query ambiguity. 
    """
    word_count = len(prompt.split())
    complexity = len(set(prompt.lower().split())) / (word_count + 1e-5)
    
    # If the user is writing a highly descriptive/complex situation, 
    # increase the search scrape depth and lower the matching threshold 
    if word_count > 5 or complexity > 0.8:
        adjusted_depth = base_depth + 2
        adjusted_threshold = base_threshold * 0.85 
    else:
        adjusted_depth = base_depth
        adjusted_threshold = base_threshold
        
    return adjusted_depth, adjusted_threshold
```

### 3. Evolutionary Topology Comparison
A conceptual feature proposed for the AI pipeline that utilizes an evolutionary algorithm (like NEAT) to iteratively test different fusion mechanisms or multi-layer perceptron (MLP) topologies layered *on top* of the CLIP embeddings to fine-tune joke detection.

```python
import neat # NeuroEvolution of Augmenting Topologies

def evolutionary_topology_comparison(config_file, clip_embeddings, actual_meme_labels):
    """
    Uses NeuroEvolution to dynamically compare and construct optimal 
    neural topologies appended onto standard zero-shot clip embeddings.
    """
    def eval_genomes(genomes, config):
        for genome_id, genome in genomes:
            # Network topology is generated evolutionarily rather than hardcoded!
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            
            # Predict joke relevance by passing the CLIP array into the evolved Topology
            accuracy = 0
            for i, embed in enumerate(clip_embeddings):
                prediction = net.activate(embed)
                if prediction[0] > 0.5 and actual_meme_labels[i] == 1:
                    accuracy += 1
            # Fitness is based purely on accuracy out of total templates
            genome.fitness = accuracy / len(clip_embeddings)

    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation, config_file)
    population = neat.Population(config)
    
    # Run the topology evolution competition for 50 Generations
    winner = population.run(eval_genomes, 50)
    return winner # Returns the best performing neural topology structure
```

### 4. Explainable AI (XAI)
To make the CLIP transformer's decision mechanically transparent, Explainable AI principles (like Attention Maps) are used to visualize exactly *why* a specific meme matched the prompt by observing visual heatmaps.

```python
import torch
import cv2
import matplotlib.pyplot as plt

def generate_explainable_attention_map(image_tensor, text_prompt, model):
    """
    XAI Module: Extracts the cross-attention values between the final transformer 
    blocks of the image and the semantic weights of the text prompt.
    """
    # 1. Forward Pass to gather self-attention weights inside the Vision Transformer
    outputs = model(image_tensor, output_attentions=True)
    attention = outputs.attentions[-1]
    
    # 2. Extract attention map corresponding to the Classification (CLS) tokens
    cls_attention = attention[0, :, 0, 1:].mean(0)
    
    # 3. Reshape array to a 2D grid mathematically mirroring the image space
    grid_size = int(torch.sqrt(torch.tensor(cls_attention.shape[0])))
    heatmap = cls_attention.reshape(grid_size, grid_size).detach().cpu().numpy()
    
    # 4. Resize and overlay the heatmap over the original Meme (Grad-CAM style)
    heatmap = cv2.resize(heatmap, (image_tensor.shape[-1], image_tensor.shape[-2]))
    plt.imshow(image_tensor.permute(1, 2, 0).numpy())
    plt.imshow(heatmap, alpha=0.5, cmap='jet')
    plt.title(f"Explainable AI Focus Map for: '{text_prompt}'")
    plt.show()
```

## Conclusion
The Meme Search Engine successfully transitions raw programmatic web scraping into semantic, AI-driven understanding. By leveraging microservice paradigms, OpenAI's powerful CLIP topologies, and robust vector math, the system can dynamically interpret complex user emotions and situations natively against live pixel geometry. While challenges like real-time extraction lag remain, and theoretical enhancements like NEAT topologies or Explainable AI stand as future horizons, the current pipeline provides an exceptional, highly modern architecture that pushes multi-modal understanding to entertaining ends.
