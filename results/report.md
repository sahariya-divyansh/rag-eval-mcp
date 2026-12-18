# RAG evaluation report

Questions: `questions.jsonl` (56). Corpus: `bundled sample docs`.

## Summary

| retriever | k | generator | accuracy | answerable | hit@k | MRR | token F1 | citations ok | refused unanswerable | false refusals |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 1 | extractive | 80.4% | 88.0% | 92.0% | 0.920 | 0.301 | 95.8% | 16.7% | 2 |
| bm25 | 3 | extractive | 78.6% | 86.0% | 94.0% | 0.927 | 0.284 | 93.8% | 16.7% | 2 |
| bm25 | 5 | extractive | 78.6% | 86.0% | 98.0% | 0.935 | 0.284 | 93.8% | 16.7% | 2 |
| dense | 1 | extractive | 71.4% | 78.0% | 82.0% | 0.820 | 0.259 | 89.1% | 16.7% | 4 |
| dense | 3 | extractive | 78.6% | 86.0% | 90.0% | 0.857 | 0.284 | 93.8% | 16.7% | 2 |
| dense | 5 | extractive | 78.6% | 86.0% | 94.0% | 0.865 | 0.284 | 93.8% | 16.7% | 2 |
| hybrid | 1 | extractive | 78.6% | 86.0% | 90.0% | 0.900 | 0.284 | 93.8% | 16.7% | 2 |
| hybrid | 3 | extractive | 78.6% | 86.0% | 92.0% | 0.907 | 0.284 | 93.8% | 16.7% | 2 |
| hybrid | 5 | extractive | 78.6% | 86.0% | 94.0% | 0.912 | 0.284 | 93.8% | 16.7% | 2 |

Best configuration: **bm25 k=1 extractive** with 80.4% accuracy.

## Accuracy by question type

| run | fact (n=31) | list (n=4) | multi (n=1) | paraphrase (n=11) | table (n=3) | unanswerable (n=6) |
|---|---:|---:|---:|---:|---:|---:|
| bm25 k=1 extractive | 100.0% | 75.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| bm25 k=3 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| bm25 k=5 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| dense k=1 extractive | 96.8% | 50.0% | 0.0% | 45.5% | 66.7% | 16.7% |
| dense k=3 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| dense k=5 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| hybrid k=1 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| hybrid k=3 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |
| hybrid k=5 extractive | 100.0% | 50.0% | 0.0% | 63.6% | 100.0% | 16.7% |

## Failures of the best configuration (bm25 k=1 extractive)

11 of 56 questions wrong. First 11:

- **q12** (paraphrase) What can I spend on food per day during a business trip?  
  expected: $60 | got: I don't know based on the provided documents.  
  why: refused, but the answer was in the documents
- **q16** (paraphrase) I want to work from Spain for two months. Who has to approve that?  
  expected: People team | got: Approved overtime is compensated with time off in lieu at a rate of 1.5 hours for every hour worked. [1]  
  why: retrieval missed the passage
- **q23** (paraphrase) How heavy is the Falcon X2?  
  expected: 895 g | got: The Falcon X2 comes with a 2-year limited warranty that covers manufacturing defects. [1]  
  why: retrieval missed the passage
- **q24** (paraphrase) How strong can the wind be for the drone to still fly safely?  
  expected: 12 m/s | got: I don't know based on the provided documents.  
  why: refused, but the answer was in the documents
- **q25** (list) Is obstacle avoidance active in Sport mode?  
  expected: disabled | got: The Falcon X2 has three flight modes, selected with the switch on the controller: normal mode allows up to 50 km/h and keeps obstacle avoidance active. [1]  
  why: passage retrieved, wrong sentence chosen
- **q33** (multi) What are the four data classification levels?  
  expected: Public + Internal + Confidential + Restricted | got: All company data falls into one of four classes: [1]  
  why: passage retrieved, wrong sentence chosen
- **q51** (unanswerable) Who is the CEO of Kestrel Dynamics?  
  expected: (should decline) | got: Kestrel Dynamics designs and builds survey drones for agriculture, mining and infrastructure inspection. [1]  
  why: answered, but should have declined
- **q53** (unanswerable) How many employees does Kestrel Dynamics have?  
  expected: (should decline) | got: Kestrel Dynamics designs and builds survey drones for agriculture, mining and infrastructure inspection. [1]  
  why: answered, but should have declined
- **q54** (unanswerable) Does the Falcon X2 record video in 8K?  
  expected: (should decline) | got: The Falcon X2 has three flight modes, selected with the switch on the controller: cine mode limits speed to 18 km/h for smooth video. [1]  
  why: answered, but should have declined
- **q55** (unanswerable) What is the office dress code?  
  expected: (should decline) | got: Dogs are welcome in the Lisbon and Denver offices on Fridays, as long as they are friendly and house-trained. [1]  
  why: answered, but should have declined
- **q56** (unanswerable) How much does the Falcon X2 cost?  
  expected: (should decline) | got: The Falcon X2 comes with a 2-year limited warranty that covers manufacturing defects. [1]  
  why: answered, but should have declined

