import numpy as np
import faiss
import pickle
from pathlib import Path

class EmbeddingMemory:
    def __init__(self, dimension=768, index_path="food_embeddings.index", metadata_path="food_metadata.pkl"):
        self.dimension = dimension
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        
        if self.index_path.exists() and self.metadata_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"Загружено {len(self.metadata)} эмбеддингов")
        else:
            self.index = faiss.IndexFlatIP(dimension)
            self.metadata = []
            print("Создана новая память эмбеддингов")
    
    def normalize(self, vec):
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm
    
    def add(self, embedding, dish_name, calories_per_100g):
        embedding = self.normalize(embedding.astype(np.float32).reshape(1, -1))
        self.index.add(embedding)
        self.metadata.append((dish_name, calories_per_100g))
        self.save()
    
    def search(self, embedding, k=1, threshold=0.6):
        if self.index.ntotal == 0:
            return None, None
        embedding = self.normalize(embedding.astype(np.float32).reshape(1, -1))
        distances, indices = self.index.search(embedding, k)
        best_distance = distances[0][0]
        if best_distance >= threshold:
            best_idx = indices[0][0]
            return self.metadata[best_idx]
        else:
            return None, None
    
    def save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        print(f"Сохранено {len(self.metadata)} эмбеддингов")