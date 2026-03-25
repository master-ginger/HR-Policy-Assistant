from sentence_transformers import SentenceTransformer
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

userRequest = input()
model=SentenceTransformer('all-MiniLM-L6-v2')
input_embedding = model.encode(userRequest)

with open('chunks.pkl','rb') as f:
    data = pickle.load(f)

chunks_strings = data['chunks']
chunk_embeddings = data['embeddings']

threshhold=0.55
vec1=np.array(input_embedding).reshape(1,-1)
for i in range(len(chunk_embeddings)):
    vec2 = np.array(chunk_embeddings[i]).reshape(1,-1)
    if cosine_similarity(vec1,vec2)>=threshhold:
        print("----------------------------")
        print(chunks_strings[i],cosine_similarity(vec1,vec2))
        print("----------------------------")
