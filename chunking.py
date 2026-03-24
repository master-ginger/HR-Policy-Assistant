from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
data=[]
with open('embeddings.pkl','rb') as f:
    data = pickle.load(f)

embeddings=data['embeddings']
sentences=data['sentences']


threshhold = 0.4  # most similar - 1, least similar -0
i=0
chunks=[]
cos=0
temp=[sentences[0]]
# print(len(sentences))
while i<len(embeddings)-1:
    vec1 = np.array(embeddings[i]).reshape(1,-1)
    vec2 = np.array(embeddings[i+1]).reshape(1,-1)
    cos=cosine_similarity(vec1,vec2)[0][0]
    # print(cos)
    if cos>=threshhold:
        temp.append(sentences[i+1])
    else:
        # print(embeddings[i],embeddings[i+1])
        chunks.append(temp)
        temp=[sentences[i+1]]
    i+=1
chunks.append(temp)

print(chunks)

model = SentenceTransformer('all-MiniLM-L6-v2')
chunk_strings = [" ".join(c) for c in chunks]
chunk_embeddings = model.encode(chunk_strings)

with open('chunks.pkl','wb') as f:
    pickle.dump({
        'chunks':chunk_strings,
        'embeddings':chunk_embeddings
    },f)

f.close()