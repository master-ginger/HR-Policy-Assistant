import pickle
import re
from sentence_transformers import SentenceTransformer
from extract import text
import nltk

# nltk.download('punkt')
# nltk.download('punkt_tab')
from nltk.tokenize import sent_tokenize

text = re.sub(r'\[\d+\]|\[note \d+\]', '', text) #removed citations
text = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4}.*?\n', '', text) #removed time stamps
text = re.sub(r'\n(?=[a-z])', ' ', text) #some sentences break into lines. They are made 1 again
# print(text)


sentences = sent_tokenize(text)

# print("Sentences: ",sentences)

for i in range(100):
    print(i,":",sentences[i])

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(sentences)

with open('embeddings.pkl','wb') as f:
    pickle.dump({
        'sentences':sentences,
        'embeddings':embeddings
    },f)

f.close()
