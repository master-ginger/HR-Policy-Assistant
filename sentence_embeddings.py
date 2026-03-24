import pickle
import re
from sentence_transformers import SentenceTransformer
text='''
Employees are required to follow company policies when applying for leave. Leave requests must be submitted through the internal system and require manager approval. Employees must ensure that leave balances are sufficient before submitting a request.

Employees working overtime must also seek prior approval from their manager. Overtime approval is separate from leave approval and follows a different process. Employees should not assume that approval for leave implies approval for overtime work.

The company provides different types of leave, including annual leave, sick leave, and unpaid leave. Each type of leave has its own eligibility criteria and approval workflow. Employees must select the correct leave type when submitting a request.

Approval for leave is based on team availability and workload. Managers may reject leave requests if project deadlines are at risk. Employees are encouraged to plan leave in advance to avoid conflicts.

Employees are also eligible for training programs offered by the company. Training requests require approval from both the manager and the HR department. Approval for training is based on relevance to the employee’s role and career development.

Training programs may be conducted during working hours or outside regular office hours. Employees attending training outside working hours are not eligible for overtime unless explicitly approved. Approval for overtime in such cases must be requested separately.

The company policy on remote work allows employees to work from home with prior approval. Remote work approval depends on job role, team requirements, and manager discretion. Employees must remain available during working hours even when working remotely.

Employees requesting remote work must ensure that their tasks are completed on time. Approval for remote work does not exempt employees from meeting deadlines or performance expectations.

Expense reimbursement policies apply to employees traveling for business purposes. Employees must submit expense claims along with supporting documents for approval. Approval for expenses depends on adherence to company guidelines.

Employees must ensure that all claims are submitted within the specified time frame. Late submissions may require additional approval from the finance team. Approval for late submissions is not guaranteed and depends on justification.
'''

sentences = re.split(r'[.?!]+',text)

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(sentences)

with open('embeddings.pkl','wb') as f:
    pickle.dump({
        'sentences':sentences,
        'embeddings':embeddings
    },f)

f.close()
